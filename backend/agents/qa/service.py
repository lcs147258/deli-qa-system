# backend/agents/qa/service.py
# 熟食问答流水线（普通 async 服务层，无 LangGraph / 无 Agent 自主决策）。
#
# 系统本质是一条确定性流水线，每一步路由都由规则/小模型/阈值决定，LLM 只负责：
#   选检索策略（四选一）、Query 改写（HyDE/子查询/回溯）、照知识库写回答。
#
# 流程：
#   用户问题
#     ├─ ① FAQ 热路径（BM25 >= 0.85 直答，不走向量）
#     ├─ ② 多轮指代消解（有历史 + 指代词 + 短追问才触发，失败回退原句）
#     ├─ ③ 意图判定（规则 -> 熟食 BERT 二分类）
#     │     └─ 通用 GENERAL            -> LLM 寒暄直答
#     └─ ④ 专业问题 -> LLM 四策略选择器（直接/HyDE/子查询/回溯）
#           -> BGE-M3 子块混合召回 -> 父块回升（Small-to-Big）-> BGE 父块精排
#                 ├─ 高置信 -> LLM 严格按知识库生成（流式，来源经 sources 字段下发前端标注）
#                 └─ 低置信 -> 固定转人工话术（不调 LLM）+ 入待补充队列
#     └─ ④ 会话历史落 MySQL conversations（最近 5 轮）
#
# 食品安全红线：低置信绝不调通用 LLM 硬答；不泄露内部配方/成本。

import asyncio
import re
from datetime import datetime
from typing import AsyncIterator, Optional

from backend.agents.qa.prompts import (
    BACKTRACK_PROMPT,
    GENERAL_ANSWER_PROMPT,
    HYDE_PROMPT,
    MULTI_QUERY_REWRITE_PROMPT,
    PARTIAL_ANSWER_PROMPT,
    RAG_ANSWER_PROMPT,
    SYSTEM_PROMPT,
)
from backend.config import get_settings
from backend.core.logger import get_logger
from backend.core.pending import enqueue_pending
from backend.core.query_classifier import LABEL_GENERAL, classify_query
from backend.core.reranker import rerank_parents, retrieve, retrieve_multi
from backend.core.strategy_selector import (
    BACKTRACK,
    DIRECT,
    HYDE,
    SUBQUERY,
    aselect_strategy,
)

logger = get_logger(__name__)

# ── 检索参数 ──────────────────────────────────────────────────
MAX_SUB_QUERIES     = 3
SUBQUERY_RECALL_K   = 8      # 每条子查询的子块召回数
SUBQUERY_PER_TOP_K  = 5      # 每条子查询回升+精排后保留的父块数（合并前）
GENERAL_MIN_PROB    = 0.85   # BERT 判"通用知识"的置信门槛，低于此按专业问题走 RAG

_WEEKDAYS_CN = ["星期一", "星期二", "星期三", "星期四", "星期五", "星期六", "星期日"]

# ── 规则集（熟食领域）──────────────────────────────────────────
_GENERAL_EXACT = {
    "你好", "您好", "hi", "hello", "嗨", "hey",
    "谢谢", "谢谢你", "感谢", "thanks", "thank you",
    "你是谁", "你叫什么", "你叫什么名字", "你是什么",
    "你能做什么", "你有什么功能", "你能帮我做什么",
    "再见", "拜拜", "bye",
}
_GENERAL_KEYWORDS = (
    "你是谁", "你叫什么", "你能做什么", "你有什么功能",
    "介绍一下你自己", "自我介绍",
    "今天天气", "天气怎么样", "讲个笑话", "说个故事",
    "今天几号", "今天是几号", "今天是星期", "现在几点",
    "现在时间", "当前时间", "星期几",
)
# 命中即确认专业问题，跳过 BERT（走 RAG 是食品安全场景的安全方向）
_SPECIALIZED_KEYWORDS = (
    "多少钱", "价格", "价目", "什么价", "啥价", "多钱", "咋卖", "怎么卖",
    "一斤", "半斤", "克重", "规格", "批发价", "零售价",
    # ⚠️ 原含 "桶子鸡"：全库（md/FAQ/菜单）检索不到这个产品，2026-10-16 移除。
    # 留着它只会把"桶子鸡怎么卖的"硬拽进 RAG，召回的却是"鸭5桶鸭鸡"的别名块
    # （只因都带"桶…鸡"），白跑一次检索还得兜底话术。分词词典里仍保留该词。
    # ⚠️ 2026-10-19：商品/类目名（酱鸭/卤味/熟食/凉菜/猪头肉/鸡爪/料汁/红油）
    # 已移至下方 _PRODUCT_KEYWORDS，不再"命中即专业"——见该处说明。
    # ⚠️ 原为 "调味料汁"：产品系列叫"调味料系列"、产品叫"五香料汁"，这个拼接串
    # 在任何真实 query 里都不会出现，等于该关键词从未生效。2026-10-16 修正为 "料汁"。
    "冷藏", "冷冻", "冷链", "温度", "消毒", "效期", "留样", "陈列", "保质期",
    # 口语化保质期说法：BERT 会把"五香料汁一桶能放多久"判成闲聊(general 0.98)导致
    # 完全不检索，靠规则兜住这类问法比加训练样本便宜。
    "能放多久", "放多久", "能放几天", "存放多久", "过期", "变质",
    "过敏原", "配料表", "营养成分",
    "贮存", "加热", "中心温度", "报损", "卫生", "操作规范", "记录", "灭蝇", "洗手",
    # 国标/标准类问法：BERT 会把"GB31654 是管什么的"判成闲聊(general)导致完全不检索，
    # 而 GB 文档就在库里。数字标准号与"国标/标准"一起兜住这类问法。
    "gb", "国标", "标准", "31654", "31605",
    # 人员资质类：用户说"从业人员健康证明"，库里写"员工持有效健康证明"，措辞不一致
    "健康证", "健康证明", "从业人员", "体检",
    # 食安投诉与交叉污染：这些被 BERT 判成闲聊的代价最大——
    # 实测"客人说吃了拉肚子怎么处理"走了闲聊通道，答成"先让客人多喝温水"，
    # 而文档明确要求"安抚 + 保留凭证 + 联系门店，不随意下结论"。
    # 食安方向的兜底宁可判成专业问题走 RAG，也不能掉进闲聊。
    "生熟", "交叉污染", "拉肚子", "腹泻", "肚子疼", "不舒服",
    "食物中毒", "中毒", "投诉", "索赔", "老鼠", "防鼠", "虫害",
    "掉地", "落地", "污染",
    "加盟", "配送", "订货", "门店", "巡店", "供应商", "证照", "营业", "员工",
)

# ── 商品/类目名：只说明"提到了我们的商品"，不等于"在问商品的事" ──────
# 陈述句里随口提到品名（"我今天吃了一个虎皮鸡爪，很好吃"）不该被当成专业
# 咨询去白跑一遍 RAG。故商品名不再"命中即专业"：必须同时出现诉求/疑问信号
# （"虎皮鸡爪怎么卖"）才判专业，否则放行给 BERT 判闲聊。
# 仍留在 _SPECIALIZED_KEYWORDS 里的是诉求/食安/标准/资质类——这句话本身
# 就是在问业务，命中即专业仍是对的（食安方向宁可走 RAG，也不能掉进闲聊）。
_PRODUCT_KEYWORDS = (
    "酱鸭", "卤味", "熟食", "凉菜", "猪头肉", "鸡爪", "料汁", "红油",
)

# 诉求/疑问信号：用来判断"提到商品"是否等于"在问商品"
_DEMAND_HINTS = (
    "多少", "怎么", "怎样", "如何", "哪里", "哪个", "哪种", "哪款",
    "有没有", "有吗", "能不能", "可不可以", "是不是", "贵不贵",
    "介绍", "说说", "讲讲", "咨询", "问一下", "了解一下",
    "吗", "呢", "？", "?",
)
# 「X是什么」式定义提问：BERT 对这一类判定不稳定——实测「麻辣小鱼是什么」判专业
# (rag 0.93)、「花鲤王是什么」「陈捌肠是什么」却被判闲聊(general≈1.0)导致完全不检索，
# 直接回"没听过这个名字"。用不含人称/指示代词的短定义句式兜住产品名问法；
# 代价可控：最坏情况是多走一次 RAG 拿兜底话术，不会出现食安/价格幻觉。
# 排除"你/我/这/那"是为了不误伤"你是什么""这是什么"这类真闲聊
# （"你是什么"另有 _GENERAL_EXACT 兜底）。
_DEFINITION_RE = re.compile(
    r"^[^你我他她它咱您这那，,。？?\s]{2,12}"
    r"(是什么|是啥|是什么东西|是啥东西)[？?]?$")


# 多轮指代词：短追问里出现这些词，说明主语依赖上一轮
_COREF_HINTS = (
    "它", "它们", "这个", "这款", "这种", "那款", "那个", "那种",
    "同上", "那它", "这货", "那个产品", "这个产品", "这款产品",
)
# 省略式追问："那猪蹄呢？""这个多少钱？"——主语是上文，疑问词在句尾（仅用于日志判定）
_COREF_ELLIPSIS_RE = re.compile(
    r"^[那这][^\s，,。？?]{0,10}(呢|怎么样|咋样|如何|多少钱|保质期|几天)[？?]?$")
# 触发消解的最大追问长度。放宽到 15 字的实测依据：真实多轮里大量是
# "需要什么条件""那供货是怎么供的""费用大概多少钱"这类**主语完全省略**的短追问，
# 只认指代词（它/这个）会漏掉它们，导致掉进闲聊或硬兜底。
# 超过这个长度的句子通常自带实体，交给常规检索即可，不必多花一次 LLM。
_COREF_MAX_LEN = 15
# 明显是寒暄/结束语的短句，不做消解（省一次 LLM，也避免被改写成怪句子）
_COREF_SKIP_EXACT = (
    "好的", "好", "谢谢", "好的谢谢", "感谢", "多谢", "明白了", "知道了",
    "嗯", "嗯嗯", "哦", "行", "可以", "不用了", "没了", "再见", "拜拜",
)


def _is_general_by_rule(query: str) -> bool:
    q = query.strip().lower()
    if q in _GENERAL_EXACT:
        return True
    return any(kw in q for kw in _GENERAL_KEYWORDS)


def _is_specialized_by_rule(query: str) -> bool:
    q = query.strip().lower()
    if any(kw in q for kw in _SPECIALIZED_KEYWORDS):
        return True
    # 商品名要"带诉求"才算专业提问；纯陈述随口提到品名，交给 BERT 判闲聊。
    if any(kw in q for kw in _PRODUCT_KEYWORDS) and any(h in q for h in _DEMAND_HINTS):
        return True
    return bool(_DEFINITION_RE.match(q.strip()))


def _current_time_str() -> str:
    now = datetime.now()
    return now.strftime(f"%Y年%m月%d日 {_WEEKDAYS_CN[now.weekday()]} %H:%M")


def _fallback_answer() -> str:
    """低置信固定话术：不调 LLM，杜绝食品安全幻觉。"""
    phone = get_settings().customer_service_phone
    return (
        "抱歉，知识库中暂未找到与您问题充分相关的可靠信息，"
        "为避免误导，我不能随意作答。\n\n"
        f"请联系人工客服咨询，电话：{phone}。"
    )


def _format_history_text(history: list[dict]) -> str:
    """MySQL 会话历史 [{'question','answer'}] -> 提示词文本。"""
    if not history:
        return "（无历史对话）"
    return "\n".join(
        f"用户：{h['question']}\nAI：{str(h['answer'])[:200]}" for h in history)


def _history_messages(history: list[dict]) -> list[dict]:
    """历史 -> OpenAI 原生多轮消息（最近 5 轮，放在 system 之后、当前问题之前）。"""
    messages = []
    for h in (history or [])[-5:]:
        messages.append({"role": "user", "content": str(h["question"])})
        messages.append({"role": "assistant", "content": str(h["answer"])[:500]})
    return messages


class QAService:
    """
    问答流水线门面。API 层只依赖：
      aanswer(...)        非流式，返回最终结果 dict
      astream_answer(...) 流式，yield ("token", str) / ("done", dict)
    """

    # ── 对外接口 ─────────────────────────────────────────────

    async def aanswer(self, query: str, session_id: str,
                      source_filter: Optional[str] = None,
                      tenant_id: str = None) -> dict:
        ctx = self._new_ctx(query, session_id, source_filter, tenant_id)
        await self._run(ctx, token_queue=None)
        return self._result(ctx)

    async def astream_answer(
        self, query: str, session_id: str,
        source_filter: Optional[str] = None,
        tenant_id: str = None,
    ) -> AsyncIterator[tuple[str, object]]:
        ctx = self._new_ctx(query, session_id, source_filter, tenant_id)
        queue: asyncio.Queue = asyncio.Queue()

        async def runner():
            try:
                await self._run(ctx, token_queue=queue)
            except Exception as e:
                logger.error("qa.pipeline_unexpected_error",
                             error=str(e)[:300], exc_info=True)
                ctx.update(answer=_fallback_answer(), sources=[],
                           answer_mode="fallback", confidence=0.0)
            finally:
                await queue.put(("__end__", None))

        task = asyncio.create_task(runner())
        while True:
            event, payload = await queue.get()
            if event == "__end__":
                break
            yield event, payload
        await task
        yield ("done", self._result(ctx))

    # ── 流水线主体 ───────────────────────────────────────────

    def _new_ctx(self, query, session_id, source_filter, tenant_id) -> dict:
        settings = get_settings()
        return {
            "query": query,
            "original_query": "",
            "session_id": session_id,
            "tenant_id": tenant_id or settings.default_tenant_id,
            "course_id": source_filter,
            "history": [],
            "answer": "",
            "sources": [],
            "answer_mode": "",
            "confidence": 0.0,
            "ranked_chunks": [],
            "strategy": DIRECT,
        }

    @staticmethod
    def _result(ctx: dict) -> dict:
        return {
            "answer": ctx.get("answer", ""),
            "sources": ctx.get("sources", []),
            "answer_mode": ctx.get("answer_mode", ""),
            "confidence": ctx.get("confidence", 0.0),
        }

    async def _run(self, ctx: dict, token_queue: Optional[asyncio.Queue]) -> None:
        query = ctx["query"]

        # ⓪ 空/纯空白输入：直接硬兜底，不进流水线。
        # 实测：空 query 会被 BERT 判成专业问题并走完 RAG，reranker 甚至给出 0.85 的高分，
        # 白跑一次检索 + 一次 LLM（约 3.5s）才输出"信息不足"。
        if not query.strip():
            logger.info("qa.empty_query_short_circuit")
            self._generate_fallback(ctx)
            return

        # ① FAQ 热路径
        answer = await self._faq_answer(query)
        if answer:
            ctx.update(answer=answer, sources=["门店常见问题库"],
                       answer_mode="faq")
            logger.info("qa.faq_hit", query=query[:30])
            await self._save_memory(ctx)
            return

        # 载入多轮历史（MySQL，失败降级为无历史）
        ctx["history"] = await self._load_history(ctx["session_id"])

        # ② 意图判定：规则 -> BERT；命中专业才走四策略检索
        settings = get_settings()
        is_specialized = await self._classify_and_retrieve(ctx)
        first_conf = ctx["confidence"]
        first_chunks = ctx["ranked_chunks"]

        # ③ 二次机会：判成闲聊，或还没到高置信门限时，若像上下文依赖的短追问，
        #    就做指代消解后重跑一次；**只有置信度变高才采纳**，否则完整回滚。
        #    为什么不做前置消解：实测会误伤本来就答得对的短问（见 _rewrite_coref 注释）。
        #    为什么门槛取高置信门限而不是部分可答门限：取 .03 太严，
        #    "那猪蹄呢？"这类第一次只有 0.10 的题会被放过，实测消解后能到 0.67。
        if ((not is_specialized
             or ctx["confidence"] < settings.high_confidence_threshold)
                and self._can_coref(ctx)):
            rewritten = await self._rewrite_coref(ctx)
            if rewritten:
                original = ctx["query"]
                ctx["original_query"] = original
                ctx["query"] = rewritten
                ok = await self._classify_and_retrieve(ctx)
                if ok and ctx["confidence"] > first_conf:
                    is_specialized = True
                    logger.info("qa.coref_adopted",
                                original=original[:30], rewritten=rewritten[:40],
                                conf_before=round(first_conf, 4),
                                conf_after=round(ctx["confidence"], 4))
                else:
                    # 改写没帮上忙：完整回滚到第一次的结果
                    ctx["query"] = original
                    ctx["confidence"] = first_conf
                    ctx["ranked_chunks"] = first_chunks
                    logger.info("qa.coref_rollback",
                                original=original[:30], rewritten=rewritten[:40],
                                conf_before=round(first_conf, 4),
                                conf_after=round(ctx["confidence"], 4))

        if not is_specialized:
            await self._generate_general(ctx, token_queue)
            await self._save_memory(ctx)
            return

        # ④ 置信度路由：高置信完整作答；灰区且有有效块走部分可答通道；其余硬兜底
        if ctx["confidence"] >= settings.high_confidence_threshold:
            await self._generate_rag(ctx, token_queue)
        elif (ctx["confidence"] >= settings.partial_confidence_threshold
              and ctx["ranked_chunks"]):
            await self._generate_rag(ctx, token_queue, partial=True)
            await self._enqueue_pending(ctx)
        else:
            self._generate_fallback(ctx)
            await self._enqueue_pending(ctx)

        await self._save_memory(ctx)

    # ── ① FAQ ────────────────────────────────────────────────

    @staticmethod
    async def _faq_answer(query: str) -> Optional[str]:
        from backend.dependencies import get_faq
        try:
            faq = get_faq()
            return await asyncio.to_thread(faq.answer, query)
        except Exception as e:
            logger.warning("qa.faq_check_failed_degrade_rag", error=str(e))
            return None

    # ── ② 多轮指代消解 ───────────────────────────────────────

    @staticmethod
    def _can_coref(ctx: dict) -> bool:
        """是否值得尝试指代消解：有历史 + 短追问 + 不是寒暄/结束语。"""
        query = (ctx.get("query") or "").strip()
        if not query or not ctx.get("history"):
            return False
        if len(query) > _COREF_MAX_LEN:
            return False
        return query not in _COREF_SKIP_EXACT and not _is_general_by_rule(query)

    async def _rewrite_coref(self, ctx: dict) -> Optional[str]:
        """把"它保质期多久？""需要什么条件"补全成依赖上文可解的完整问题。

        ⚠️ 与 HYDE / BACKTRACK 的改写性质相反，不要把两者混为一谈：
        - HYDE / BACKTRACK 是**抽象化**改写，会丢掉原问题的具体锚点，
          与库里占比很高的通用国标段落更相似 → 只能用于扩充召回池，精排必须锚定原 query。
        - 指代消解是**补全**改写，补出来的就是用户真实意图，不丢锚点
          → 改写结果同时用于召回与精排。

        调用方必须做"变好才采纳"的比较（见 _run）：实测存在消解反而变差的情况
        （"配送多久送一次"原样检索能答对，补全成"加盟配送多久送一次"后反而检索不到）。
        任何异常都返回 None，绝不因消解失败阻断问答。
        """
        query = ctx.get("query") or ""
        history = ctx.get("history") or []
        from backend.agents.qa.prompts import COREF_REWRITE_PROMPT
        from backend.core.llm_factory import get_llm
        try:
            llm = get_llm("qa", temperature=0.0)
            out = await llm.achat(
                [{"role": "user", "content": COREF_REWRITE_PROMPT.format(
                    history=_format_history_text(history[-3:]), query=query)}],
                max_tokens=64,
            )
            rewritten = out.strip().split("\n")[0].strip()
            if rewritten and len(rewritten) <= 60 and rewritten != query:
                return rewritten
            logger.info("qa.coref_noop", query=query[:30])
        except Exception as e:
            logger.warning("qa.coref_failed_use_original", error=str(e)[:200])
        return None

    async def _classify_and_retrieve(self, ctx: dict) -> bool:
        """意图判定 + 四策略检索；返回是否为专业问题。"""
        if not await self._is_specialized(ctx):
            return False
        ctx["strategy"] = await aselect_strategy(ctx["query"])
        await self._retrieve_by_strategy(ctx)
        return True

    # ── ③ 意图判定 ───────────────────────────────────────────

    async def _is_specialized(self, ctx: dict) -> bool:
        query = ctx["query"]

        if _is_general_by_rule(query):
            logger.info("classify.general_by_rule", query=query[:30])
            return False

        if _is_specialized_by_rule(query):
            logger.info("classify.specialized_by_rule", query=query[:30])
            return True

        loop = asyncio.get_running_loop()
        label, scores = await loop.run_in_executor(None, classify_query, query)
        if label == LABEL_GENERAL and scores[LABEL_GENERAL] >= GENERAL_MIN_PROB:
            logger.info("classify.general_by_bert",
                        query=query[:30], prob=round(scores[LABEL_GENERAL], 4))
            return False

        logger.info("classify.specialized_by_bert",
                    query=query[:30],
                    prob_general=round(scores[LABEL_GENERAL], 4))
        return True

    # ── ③ 四策略检索 ─────────────────────────────────────────

    async def _retrieve_by_strategy(self, ctx: dict) -> None:
        strategy = ctx["strategy"]
        query = ctx["query"]
        loop = asyncio.get_running_loop()
        settings = get_settings()

        if strategy == HYDE:
            # 改写文本只用于扩充召回池，精排锚点仍是原 query（见 retrieve_multi 文档）
            retrieve_query = await self._hyde_document(ctx)
            ranked, confidence = await loop.run_in_executor(
                None,
                lambda: retrieve_multi(query, ctx["tenant_id"], ctx["course_id"],
                                       expand_queries=[retrieve_query],
                                       recall_top_k=settings.recall_top_k,
                                       rerank_top_k=settings.rerank_top_k,
                                       min_score=settings.min_relevant_score),
            )
        elif strategy == BACKTRACK:
            base_query = await self._backtrack_query(ctx)
            ranked, confidence = await loop.run_in_executor(
                None,
                lambda: retrieve_multi(query, ctx["tenant_id"], ctx["course_id"],
                                       expand_queries=[base_query],
                                       recall_top_k=settings.recall_top_k,
                                       rerank_top_k=settings.rerank_top_k,
                                       min_score=settings.min_relevant_score),
            )
        elif strategy == SUBQUERY:
            ranked, confidence = await self._retrieve_subqueries(ctx)
        else:  # DIRECT
            ranked, confidence = await loop.run_in_executor(
                None,
                lambda: retrieve(query, ctx["tenant_id"], ctx["course_id"],
                                 settings.recall_top_k, settings.rerank_top_k,
                                 settings.min_relevant_score),
            )

        ctx["ranked_chunks"] = [
            {"content": d.content, "score": d.score, "metadata": d.metadata}
            for d in ranked
        ]
        ctx["confidence"] = confidence
        logger.info("qa.retrieve_done", strategy=strategy,
                    ranked=len(ctx["ranked_chunks"]),
                    confidence=round(confidence, 4))

    async def _hyde_document(self, ctx: dict) -> str:
        """VAGUE/HYDE：生成假设文档扩充语义；失败回退原问题。"""
        from backend.core.llm_factory import get_llm
        try:
            llm = get_llm("qa", temperature=0.3)
            doc = await llm.achat([{"role": "user", "content": HYDE_PROMPT.format(
                history=_format_history_text(ctx["history"]), query=ctx["query"])}])
            doc = doc.strip()
            logger.info("qa.hyde_done", query=ctx["query"][:30], doc_len=len(doc))
            return doc or ctx["query"]
        except Exception as e:
            logger.warning("qa.hyde_failed_use_original", error=str(e)[:200])
            return ctx["query"]

    async def _backtrack_query(self, ctx: dict) -> str:
        """BACKTRACK：Step-back 改写为基础问题；失败回退原问题。"""
        from backend.core.llm_factory import get_llm
        try:
            llm = get_llm("qa", temperature=0.1)
            base = await llm.achat([{"role": "user", "content": BACKTRACK_PROMPT.format(
                query=ctx["query"])}], max_tokens=128)
            base = base.strip().split("\n")[0].strip()
            logger.info("qa.backtrack_done",
                        query=ctx["query"][:30], base_query=base[:50])
            return base or ctx["query"]
        except Exception as e:
            logger.warning("qa.backtrack_failed_use_original", error=str(e)[:200])
            return ctx["query"]

    async def _retrieve_subqueries(self, ctx: dict):
        """SUBQUERY：拆子查询 -> 各路父块检索 -> 合并去重 -> 对原问题统一父块精排。"""
        from backend.core.llm_factory import get_llm

        query = ctx["query"]
        last_ai = ctx["history"][-1]["answer"] if ctx["history"] else ""
        sub_queries = [query]
        try:
            llm = get_llm("qa", temperature=0.3)
            raw = await llm.achat([{"role": "user", "content":
                                    MULTI_QUERY_REWRITE_PROMPT.format(
                                        last_answer=last_ai[:500] or "（无上一轮回答）",
                                        query=query)}])
            sub_queries = [
                line.lstrip("0123456789.-）)、 ").strip()
                for line in raw.strip().split("\n")
                if line.strip() and len(line.strip()) > 3
            ][:MAX_SUB_QUERIES] or [query]
        except Exception as e:
            logger.warning("qa.subquery_rewrite_failed", error=str(e)[:200])
        logger.info("qa.subqueries", original=query[:30], queries=sub_queries)

        loop = asyncio.get_running_loop()

        async def one(sub_q: str):
            return await loop.run_in_executor(
                None,
                lambda: retrieve(sub_q, ctx["tenant_id"], ctx["course_id"],
                                 SUBQUERY_RECALL_K, SUBQUERY_PER_TOP_K,
                                 get_settings().min_relevant_score),
            )

        results = await asyncio.gather(*[one(q) for q in sub_queries])

        # 父块按内容去重（保留各路最高分）
        merged: dict[str, dict] = {}
        for docs, _ in results:
            for d in docs:
                key = d.content[:200]
                if key not in merged or d.score > merged[key]["score"]:
                    merged[key] = {"content": d.content,
                                   "score": d.score, "metadata": d.metadata}
        logger.info("qa.subquery_merged",
                    lanes=len(sub_queries), unique_parents=len(merged))
        return await loop.run_in_executor(
            None, rerank_parents, query, list(merged.values()))

    # ── ④ 生成 ───────────────────────────────────────────────

    async def _generate_rag(self, ctx: dict,
                            token_queue: Optional[asyncio.Queue],
                            partial: bool = False) -> None:
        from backend.core.llm_factory import get_llm

        settings = get_settings()
        chunks = ctx["ranked_chunks"]

        context_parts, sources = [], []
        for i, chunk in enumerate(chunks, 1):
            context_parts.append(f"【参考{i}】\n{chunk['content']}")
            name = chunk.get("metadata", {}).get("source_name", "业务文档")
            if name and name not in sources:
                sources.append(name)

        prompt_tpl = PARTIAL_ANSWER_PROMPT if partial else RAG_ANSWER_PROMPT
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        messages += _history_messages(ctx["history"])
        messages.append({"role": "user", "content": prompt_tpl.format(
            context="\n\n".join(context_parts),
            query=ctx["query"],
            phone=settings.customer_service_phone,
        )})

        llm = get_llm("qa", temperature=settings.llm_temperature)
        try:
            body = await self._produce(llm, messages, token_queue)
            body = body.strip()
        except Exception as e:
            # LLM 故障（鉴权/限流/超时）fail-safe：不向前端抛技术错误，转人工
            logger.error("qa.rag_llm_failed_fallback", error=str(e)[:200])
            answer = _fallback_answer()
            ctx.update(answer=answer, sources=[], answer_mode="fallback")
            return

        # 来源不再拼进正文：由 WS end 事件下发 sources，前端渲染「数据来源」标注条
        mode = "partial_rag" if partial else "rag"
        ctx.update(answer=body, sources=sources, answer_mode=mode)
        logger.info("qa.rag_done", mode=mode, answer_len=len(body),
                    sources=sources, confidence=round(ctx["confidence"], 4))

    async def _generate_general(self, ctx: dict,
                                token_queue: Optional[asyncio.Queue]) -> None:
        from backend.core.llm_factory import get_llm

        prompt = GENERAL_ANSWER_PROMPT.format(
            current_time=_current_time_str(),
            history=_format_history_text(ctx["history"]),
            query=ctx["query"],
        )
        llm = get_llm("qa", temperature=0.3)
        try:
            answer = (await self._produce(
                llm, [{"role": "user", "content": prompt}], token_queue)).strip()
        except Exception as e:
            logger.error("qa.general_llm_failed_fallback", error=str(e)[:200])
            answer = "您好，我是智慧出品熟食店的客服，有产品或门店的问题随时问我～"

        ctx.update(answer=answer, sources=[],
                   answer_mode="general", confidence=1.0)
        logger.info("qa.general_done", answer_len=len(answer))

    @staticmethod
    async def _produce(llm, messages: list[dict],
                       token_queue: Optional[asyncio.Queue]) -> str:
        """流式/非流式统一出口：流式时逐 token 入队并累积全文。"""
        if token_queue is None:
            return await llm.achat(messages)
        parts = []
        async for token in llm.astream(messages):
            parts.append(token)
            await token_queue.put(("token", token))
        return "".join(parts)

    def _generate_fallback(self, ctx: dict) -> None:
        answer = _fallback_answer()
        logger.info("qa.fallback",
                    confidence=round(ctx["confidence"], 4),
                    query=ctx["query"][:30])
        ctx.update(answer=answer, sources=[], answer_mode="fallback")

    # ── 旁路：待补充队列 + 会话落库 ────────────────────────────

    @staticmethod
    async def _enqueue_pending(ctx: dict) -> None:
        try:
            await asyncio.to_thread(
                enqueue_pending, ctx["query"], ctx.get("answer", ""),
                float(ctx.get("confidence", 0.0)))
        except Exception as e:
            logger.warning("qa.enqueue_pending_failed", error=str(e))

    @staticmethod
    async def _load_history(session_id: str) -> list[dict]:
        from backend.dependencies import get_mysql_client
        try:
            client = get_mysql_client()
            if getattr(client, "available", False):
                return await asyncio.to_thread(
                    client.fetch_recent_history, session_id, 5)
        except Exception as e:
            logger.warning("qa.load_history_failed", error=str(e))
        return []

    @staticmethod
    async def _save_memory(ctx: dict) -> None:
        from backend.dependencies import get_mysql_client
        try:
            client = get_mysql_client()
            if getattr(client, "available", False):
                await asyncio.to_thread(
                    client.insert_conversation,
                    ctx["session_id"], ctx["query"], ctx.get("answer", ""))
                logger.info("qa.memory_saved", session_id=ctx["session_id"])
        except Exception as e:
            logger.warning("qa.save_memory_failed", error=str(e))
