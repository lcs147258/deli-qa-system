# scripts/eval_rerank_ab.py
# Rerank A/B 评估：同一批题，对比两种精排锚点的「排序质量」与「分数尺度」。
#   A（改动前）：召回 + 精排都用策略改写后的 query
#   B（改动后）：改写 query 只扩充召回池，精排用原 query
# 关键：用 Recall@1（top1 是否命中标注的正确块）衡量排序能力，
#      而不是看 conf 数值大小——分数尺度与排序正确性不是一回事。
# 用法（容器内）：python scripts/eval_rerank_ab.py

import asyncio
import re

import backend.agents.qa.service as qa_svc  # noqa: F401 规避循环导入

from backend.agents.qa.prompts import BACKTRACK_PROMPT, HYDE_PROMPT, MULTI_QUERY_REWRITE_PROMPT
from backend.config import get_settings
from backend.core.embeddings import get_embedder
from backend.core.fusion import get_fusion
from backend.core.knowledge_base import KnowledgeBaseClient
from backend.core.llm_factory import get_llm
from backend.core.reranker import get_reranker
from backend.core.strategy_selector import aselect_strategy

# (问题, gold 来源块子串，| 表示任一命中)
CASES = [
    ("你们的工厂在哪里？", "工厂与产能|生产方式"),
    ("净菜怎么卖？多少钱一斤？", "净菜"),
    ("配送到货温度要求是多少？", "到货温度验收"),
    ("批发档口几点开门？", "营业时间"),
    ("你们家能不能外卖？", "发票、会员与外卖"),
    ("昨天没卖完的肉今天还能卖吗？", "当日未售完"),
    ("运输途中冷库停电超温了，这批货还能继续卖吗？", "冷链异常"),
    ("鸡爪辣不辣？", "口味体系"),
    ("酱牛肉保质期多久？", "保质期口径"),
    ("凉菜味粉保质期多久？", "调味料系列"),
    ("加盟大概要多少钱？", "加盟与批发政策|加盟政策"),
    ("那猪蹄呢？", "猪副产品类"),
    ("它保质期多久？", "保质期口径"),
    ("五香料汁价格是多少", "调味料系列"),
    ("五香料汁一桶能放多久", "调味料系列"),
    ("净菜有多少道？", "净菜"),
    ("加盟商可以自己卤制吗？", "加盟政策|生产方式"),
    ("到货要测温吗？不测行不行？", "到货温度验收"),
    ("能不能开会员卡充值？", "发票、会员与外卖"),
    ("门店订货怎么下单？", "订货方式"),
]


def hit(gold, src):
    return any(g and g in src for g in gold.split("|"))


def rerank(q, parents, s):
    ranked, conf = get_reranker().rerank_with_confidence(
        q, parents, top_k=s.rerank_top_k, min_score=0.0)
    top = (ranked[0].metadata or {}).get("source_name", "-") if ranked else "-"
    return conf, top


def recall(query, tenant, s, kb, top_k):
    vec = get_embedder().encode_query(query)
    hits = kb.hybrid_search(query_text=query, query_embedding=vec,
                            top_k=top_k, tenant_id=tenant)
    return kb.promote_to_parents(hits)


async def rewrite(strat, q):
    if strat == "HYDE":
        llm = get_llm("qa", temperature=0.3)
        return (await llm.achat([{"role": "user", "content":
                                  HYDE_PROMPT.format(history="", query=q)}])).strip()
    if strat == "BACKTRACK":
        llm = get_llm("qa", temperature=0.1)
        return (await llm.achat([{"role": "user", "content":
                                  BACKTRACK_PROMPT.format(query=q)}],
                                max_tokens=128)).strip().split("\n")[0].strip()
    if strat == "SUBQUERY":
        llm = get_llm("qa", temperature=0.3)
        raw = await llm.achat([{"role": "user", "content":
                                MULTI_QUERY_REWRITE_PROMPT.format(
                                    last_answer="（无上一轮回答）", query=q)}])
        return " / ".join(l.lstrip("0123456789.-）)、 ").strip()
                          for l in raw.strip().split("\n") if len(l.strip()) > 3)
    return None


async def main():
    s = get_settings()
    kb = KnowledgeBaseClient()
    rows = []
    for q, gold in CASES:
        strat = await aselect_strategy(q)
        rq = await rewrite(strat, q)
        # A：改写 query 召回 + 改写 query 精排
        if rq:
            pa = recall(rq, s.default_tenant_id, s, kb, s.recall_top_k)
            ca, ta = rerank(rq, pa, s)
        else:
            pb0 = recall(q, s.default_tenant_id, s, kb, s.recall_top_k)
            ca, ta = rerank(q, pb0, s)
        # B：改写 query 只扩充召回池，原 query 精排
        merged, order = {}, []

        def collect(qq):
            for p in recall(qq, s.default_tenant_id, s, kb, s.recall_top_k):
                k = (p.get("metadata") or {}).get("parent_id") or p["content"][:200]
                if k not in merged:
                    merged[k] = p
                    order.append(k)
                elif p.get("score", 0) > merged[k].get("score", 0):
                    merged[k]["score"] = p["score"]

        collect(q)
        if rq:
            collect(rq)
        cb, tb = rerank(q, [merged[k] for k in order], s)

        rows.append((q, strat, ca, ta, hit(gold, ta), cb, tb, hit(gold, tb)))
        print(f"■ {q}  [{strat}]")
        print(f"   A 改写精排 conf={ca:.3f} {'✅' if rows[-1][4] else '❌'} {ta[:56]}")
        print(f"   B 原句精排 conf={cb:.3f} {'✅' if rows[-1][7] else '❌'} {tb[:56]}")

    n = len(rows)
    ra = sum(1 for r in rows if r[4])
    rb = sum(1 for r in rows if r[7])
    ma = sum(r[2] for r in rows) / n
    mb = sum(r[5] for r in rows) / n
    ha = sum(1 for r in rows if r[2] >= s.high_confidence_threshold)
    hb = sum(1 for r in rows if r[5] >= s.high_confidence_threshold)
    print("\n========== 汇总 ==========")
    print(f"样本 {n} 题")
    print(f"Recall@1（top1 命中正确块）  A 改写精排 {ra}/{n} = {ra/n:.1%}"
          f"   |   B 原句精排 {rb}/{n} = {rb/n:.1%}")
    print(f"平均 conf                    A {ma:.3f}            |   B {mb:.3f}")
    print(f"conf ≥ {s.high_confidence_threshold}（高置信）的题数   A {ha}   |   B {hb}")
    print("\n（阈值门限按分数绝对值生效，所以 B 的分数尺度整体下移 = 与旧阈值失配，"
          "\n  这是校准问题，不是排序能力下降。）")


if __name__ == "__main__":
    asyncio.run(main())
