# backend/faq/bm25_search.py
# BM25 热路径（迁移自 mysql_qa/retrieval/bm25_search.py）。
# 三道闸门，全部通过才返回 FAQ 答案，任一不过即降级交 RAG 通道：
#   ① 答案缓存 -> ② softmax 归一化打分 >= 阈值
#   -> ③ 属性槽位一致性校验（规则，零模型）
#   -> ④ embedding 同义复核（本地 bge-small-zh，默认关闭，灰度放量）
# ③④ 都是「复核」不是「召回」：只对 BM25 已选中的那 1 条做判断。

import hashlib
import time

import numpy as np
from rank_bm25 import BM25Okapi

from backend.config import get_settings
from backend.core.logger import get_logger
from backend.faq.preprocess import preprocess_text
from backend.faq.slot_guard import consistent as slot_consistent, slots_of

logger = get_logger(__name__)


class BM25Search:
    def __init__(self, redis_client, mysql_client, threshold: float = None):
        self.redis_client = redis_client
        self.mysql_client = mysql_client
        self.threshold = threshold or get_settings().faq_bm25_threshold
        self.slot_guard = get_settings().faq_slot_guard

        # 第二道复核（embedding 级联），默认关闭；开启后才惰性加载模型
        self.emb_confirm = get_settings().faq_embedding_confirm
        self.emb_min_score = get_settings().faq_embedding_min_score
        self._emb = None         # LocalBGEEmbedder 实例
        self._emb_mat = None     # (N, 512) 语料问题向量，行序与 original_questions 对齐
        self._emb_failed = False # 加载失败后永久放弃，不再重试（避免每问都卡）

        self.bm25 = None
        self.questions = None            # 分词后语料
        self.original_questions = None   # 原始问题（回查答案用）

        self._load_data()
        # 闸门参数 + 语料内容指纹：任何一项变化都让答案缓存 key 版本失效，
        # 旧答案自动作废，避免「收紧闸门后陈旧答案仍命中并遮罩新闸」。
        self.answer_version = self._compute_answer_version()

    def _compute_answer_version(self):
        parts = [
            f"t{self.threshold}",
            f"sg{int(self.slot_guard)}",
            f"ec{int(self.emb_confirm)}",
            f"em{self.emb_min_score}",
        ]
        if self.original_questions:
            h = hashlib.md5(
                "\n".join(self.original_questions).encode("utf-8")).hexdigest()[:8]
            parts.append(f"c{h}")
        return "_".join(parts)

    def _load_data(self):
        """Redis 缓存优先，未命中则 MySQL -> 分词 -> 回填。"""
        # 语料一旦重载，旧的向量矩阵行序就失效了，必须作废让下次惰性重建
        self._emb_mat = None
        if not getattr(self.mysql_client, "available", False):
            logger.warning("faq.mysql_unavailable_channel_down")
            return

        original_key = 'deli:qa_original_questions'
        tokenized_key = 'deli:qa_tokenized_questions'

        self.original_questions = self.redis_client.get_data(original_key)
        tokenized_questions = self.redis_client.get_data(tokenized_key)

        if not self.original_questions or not tokenized_questions:
            rows = self.mysql_client.fetch_questions()
            if not rows:
                logger.warning("faq.empty_corpus")
                return
            tokenized_questions = [preprocess_text(q[0]) for q in rows]
            self.original_questions = [q[0] for q in rows]
            self.redis_client.set_data(original_key, self.original_questions)
            self.redis_client.set_data(tokenized_key, tokenized_questions)
            logger.info("faq.corpus_loaded_from_mysql", count=len(rows))

        self.questions = tokenized_questions
        self.bm25 = BM25Okapi(self.questions)
        logger.info("faq.bm25_ready", corpus=len(self.questions))

    @property
    def available(self) -> bool:
        return self.bm25 is not None

    @staticmethod
    def _softmax(scores):
        exp_scores = np.exp(scores - np.max(scores))
        return exp_scores / np.sum(exp_scores)

    # ── 第二道复核：本地 embedding 同义校验 ──────────────────────
    # 为什么需要它：槽位词典是人工枚举的，只覆盖 96 条语料中的 41 条（43%）。
    # 「放冰箱能到明天吗」这类口语问法词典认不出，BM25 却能靠字面重合高分命中
    # 「XX 怎么保存」，此时只有语义能挡住。
    # 为什么不用 get_embedder()：那会拿到生产用的 SiliconFlow 在线 bge-m3，
    # 而 FAQ 是本项目唯一零网络依赖的通道，不能把两条腿绑到同一根绳上。
    def _ensure_emb_matrix(self):
        """惰性加载本地模型并编码全部 FAQ 问句（首次调用一次，之后复用）。"""
        if self._emb_mat is not None:
            return self._emb_mat
        if self._emb_failed or not self.original_questions:
            return None
        t0 = time.perf_counter()
        try:
            if self._emb is None:
                from backend.core.embeddings import LocalBGEEmbedder
                # 注意：走 LocalBGEEmbedder 而不是 get_embedder()，
                # 后者按 EMBEDDING_BACKEND 返回，生产是 siliconflow（要走网络）。
                self._emb = LocalBGEEmbedder()
            self._emb_mat = np.asarray(
                self._emb.encode_documents(self.original_questions),
                dtype=np.float32)
            logger.info("faq.emb_matrix_ready", corpus=len(self.original_questions),
                        dim=self._emb_mat.shape[1],
                        cost_ms=round((time.perf_counter() - t0) * 1000, 1))
        except Exception as e:
            # 加载失败（权重缺失 / OOM / transformers 版本问题）就永久放弃，
            # 退回「BM25 + 槽位校验」的现状，绝不让 FAQ 通道因此不可用。
            self._emb_failed = True
            logger.warning("faq.emb_unavailable_fallback_bm25", error=str(e)[:200])
            return None
        return self._emb_mat

    def _emb_confirm(self, query: str, hit_idx: int) -> bool:
        """
        校验 query 与「BM25 已选中的那条问句」是否语义同义。
        注意比较对象是 BM25 挑出来的第 hit_idx 条，不是重新检索 top1 ——
        这是复核（verify），不是二次召回（retrieve）。
        :return: True=放行，False=拒绝转 RAG。拿不到模型或异常一律 True。
        """
        mat = self._ensure_emb_matrix()
        if mat is None or hit_idx >= mat.shape[0]:
            return True
        try:
            v = np.asarray(self._emb.encode_query(query), dtype=np.float32)
            sim = float(mat[hit_idx] @ v)   # 已 L2 归一化 -> 点积即余弦
            if sim < self.emb_min_score:
                logger.info("faq.emb_reject", sim=round(sim, 3),
                            min_score=self.emb_min_score,
                            query=query,
                            hit=self.original_questions[hit_idx])
                return False
            return True
        except Exception as e:
            logger.warning("faq.emb_confirm_error_pass", error=str(e)[:200])
            return True

    def search(self, query, threshold=None):
        """
        :return: (answer, need_rag)
                 命中: (答案, False)；未命中/异常: (None, True) —— 降级走 RAG
        """
        threshold = threshold or self.threshold
        if not query or not isinstance(query, str):
            return None, True
        if not self.available:
            return None, True

        cached_answer = self.redis_client.get_answer(query, self.answer_version)
        if cached_answer:
            return cached_answer, False

        try:
            query_tokens = preprocess_text(query)
            scores = self.bm25.get_scores(query_tokens)
            softmax_score = self._softmax(scores)
            best_idx = int(softmax_score.argmax())
            best_score = float(softmax_score[best_idx])

            if best_score >= threshold:
                original_question = self.original_questions[best_idx]
                # 分数够只说明「竞争赢了」，不代表答得对：
                # 主体在库里只有一条问答时，「XX新鲜吗」能以满分命中「XX多少钱」。
                # 属性槽位对不上就放弃这条路径，让 RAG 去答。
                if self.slot_guard and not slot_consistent(query, original_question):
                    logger.info("faq.guard_reject", score=round(best_score, 3),
                                query=query, hit=original_question,
                                query_slots=sorted(slots_of(query)),
                                hit_slots=sorted(slots_of(original_question)))
                    return None, True
                # 第二道：语义同义复核（AND 级联，两道都过才返回 FAQ 答案）
                if self.emb_confirm and not self._emb_confirm(query, best_idx):
                    return None, True
                answer = self.mysql_client.fetch_answer(original_question)
                if answer:
                    self.redis_client.set_data(
                        self.redis_client.answer_key(query, self.answer_version), answer)
                    logger.info("faq.hit", score=round(best_score, 3),
                                question=original_question)
                    return answer, False

            logger.info("faq.miss", best_score=round(best_score, 3),
                        threshold=threshold)
            return None, True
        except Exception as e:
            logger.error("faq.search_error", error=str(e))
            return None, True
