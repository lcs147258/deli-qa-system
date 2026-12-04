# backend/faq/bm25_search.py
# BM25 热路径（迁移自 mysql_qa/retrieval/bm25_search.py）：
# 答案缓存 -> 去标点精确匹配 -> softmax / 唯一正分且查询词⊆问句 -> 否则交 RAG。
#
# 为何不只靠全量 softmax：价目类 FAQ 大量共享「多少钱」，softmax 会被摊薄，
# 连「猪肝多少钱」对「猪肝多少钱？」也只有 ~0.80（阈值 0.85）——漏报后若 RAG
# 对短问/长表也低置信，就会错误转人工。精确匹配与「唯一正分+词覆盖」在保持
# 精确率优先的前提下补回短品名漏报；多正分歧义或带无关修饰词的问法仍走 RAG。

import re

import numpy as np
from rank_bm25 import BM25Okapi

from backend.config import get_settings
from backend.core.logger import get_logger
from backend.faq.preprocess import preprocess_text

logger = get_logger(__name__)

# 去空白与常见中英文标点，使「猪肝多少钱」能对齐语料里的「猪肝多少钱？」
_FAQ_PUNCT_RE = re.compile(r"[\s\?？!！。\.\,，、；;：:\"'“”‘’（）()【】\[\]《》…]+")
_UNIQUE_HIT_MIN_RAW = 1.0  # 唯一正分命中的最低 BM25 原始分，过滤全零噪声


def normalize_faq_question(text: str) -> str:
    """FAQ 问句归一化：小写 + 去空白标点，用于精确对齐。"""
    if not text or not isinstance(text, str):
        return ""
    return _FAQ_PUNCT_RE.sub("", text.strip().lower())


class BM25Search:
    def __init__(self, redis_client, mysql_client, threshold: float = None):
        self.redis_client = redis_client
        self.mysql_client = mysql_client
        self.threshold = threshold or get_settings().faq_bm25_threshold

        self.bm25 = None
        self.questions = None            # 分词后语料
        self.original_questions = None   # 原始问题（回查答案用）
        self._normalized_index = {}      # 归一化问句 -> 语料下标

        self._load_data()

    def _rebuild_normalized_index(self):
        index = {}
        for i, question in enumerate(self.original_questions or []):
            key = normalize_faq_question(question)
            if key and key not in index:
                index[key] = i
        self._normalized_index = index

    def _load_data(self):
        """Redis 缓存优先，未命中则 MySQL -> 分词 -> 回填。"""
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
        self._rebuild_normalized_index()
        logger.info("faq.bm25_ready", corpus=len(self.questions))

    @property
    def available(self) -> bool:
        return self.bm25 is not None

    @staticmethod
    def _softmax(scores):
        exp_scores = np.exp(scores - np.max(scores))
        return exp_scores / np.sum(exp_scores)

    def _return_hit(self, query: str, original_question: str, score: float,
                    hit_via: str):
        answer = self.mysql_client.fetch_answer(original_question)
        if not answer:
            return None, True
        self.redis_client.set_data(
            self.redis_client.answer_key(query), answer)
        logger.info("faq.hit", score=round(score, 3), hit_via=hit_via,
                    question=original_question)
        return answer, False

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

        cached_answer = self.redis_client.get_answer(query)
        if cached_answer:
            return cached_answer, False

        try:
            # 1) 去标点精确匹配：不受「多少钱」同类题 softmax 稀释影响
            exact_idx = self._normalized_index.get(normalize_faq_question(query))
            if exact_idx is not None:
                return self._return_hit(
                    query, self.original_questions[exact_idx], 1.0, "exact")

            query_tokens = preprocess_text(query)
            scores = self.bm25.get_scores(query_tokens)
            softmax_score = self._softmax(scores)
            best_idx = int(softmax_score.argmax())
            best_score = float(softmax_score[best_idx])

            # 2) 全量 softmax 达阈值（原逻辑，精确率优先）
            if best_score >= threshold:
                return self._return_hit(
                    query, self.original_questions[best_idx], best_score,
                    "softmax")

            # 3) 唯一正分 + 查询词 ⊆ 命中问句：
            #    「猪肝」可命中唯一的「猪肝多少钱？」；但「猪肝好吃吗/怎么保存」里
            #    多出来的词若不在该问句中，即使语料无竞争正分也绝不直答（交 RAG）。
            positive = np.asarray(scores) > 1e-9
            best_question_tokens = set(self.questions[best_idx])
            query_covered = bool(query_tokens) and all(
                tok in best_question_tokens for tok in query_tokens
                if tok.strip() and not _FAQ_PUNCT_RE.fullmatch(tok)
            )
            if (int(positive.sum()) == 1
                    and float(scores[best_idx]) >= _UNIQUE_HIT_MIN_RAW
                    and query_covered):
                return self._return_hit(
                    query, self.original_questions[best_idx], best_score,
                    "unique_positive")

            logger.info("faq.miss", best_score=round(best_score, 3),
                        threshold=threshold,
                        best_question=self.original_questions[best_idx])
            return None, True
        except Exception as e:
            logger.error("faq.search_error", error=str(e))
            return None, True
