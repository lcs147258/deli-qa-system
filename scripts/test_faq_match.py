# scripts/test_faq_match.py
# 离线校验 FAQ 命中规则（不依赖 MySQL/Redis/Milvus/完整后端依赖）：
#   - 去标点精确匹配：「猪肝多少钱」应对齐「猪肝多少钱？」
#   - 唯一正分：「猪肝」应命中唯一含该词的价目 FAQ
#   - 精确率优先：「鸡胗新鲜吗」等多正分歧义问必须 Miss，交 RAG
#
# 用法：python scripts/test_faq_match.py

import csv
import re
import sys
from pathlib import Path

import jieba
import numpy as np
from rank_bm25 import BM25Okapi

ROOT = Path(__file__).resolve().parent.parent

# 与 backend/faq/preprocess.py / bm25_search.py 保持同步
_DELI_WORDS = [
    "卤味", "卤菜", "熟食", "凉菜", "酱鸭", "桶子鸡", "虎皮鸡爪", "猪头肉",
    "猪耳朵", "猪蹄", "猪肝", "猪尾巴", "鸡爪", "鸡胗", "皮冻", "烧鸡",
    "荷叶鸡", "椒麻鸡", "酱牛肉", "多少钱", "调味料汁", "八大拌", "五香料汁",
    "凉菜红油", "现拌", "效期", "报损", "冷链", "真空包装", "散装", "袋装",
    "批发", "加盟", "智慧出品", "卤智深",
]
for _w in _DELI_WORDS:
    jieba.add_word(_w)

_FAQ_PUNCT_RE = re.compile(r"[\s\?？!！。\.\,，、；;：:\"'“”‘’（）()【】\[\]《》…]+")
_UNIQUE_HIT_MIN_RAW = 1.0


def normalize_faq_question(text: str) -> str:
    if not text or not isinstance(text, str):
        return ""
    return _FAQ_PUNCT_RE.sub("", text.strip().lower())


def preprocess_text(text: str) -> list[str]:
    return jieba.lcut(text.lower())


def _softmax(scores):
    exp_scores = np.exp(scores - np.max(scores))
    return exp_scores / np.sum(exp_scores)


def decide(query: str, questions: list[str], tokenized: list[list[str]],
           bm25: BM25Okapi, norm_index: dict[str, int], threshold: float = 0.85):
    exact_idx = norm_index.get(normalize_faq_question(query))
    if exact_idx is not None:
        return "exact", questions[exact_idx], 1.0

    query_tokens = preprocess_text(query)
    scores = bm25.get_scores(query_tokens)
    sm = _softmax(scores)
    best_idx = int(sm.argmax())
    best_score = float(sm[best_idx])
    if best_score >= threshold:
        return "softmax", questions[best_idx], best_score

    positive = np.asarray(scores) > 1e-9
    best_question_tokens = set(tokenized[best_idx])
    query_covered = bool(query_tokens) and all(
        tok in best_question_tokens for tok in query_tokens
        if tok.strip() and not _FAQ_PUNCT_RE.fullmatch(tok)
    )
    if (int(positive.sum()) == 1
            and float(scores[best_idx]) >= _UNIQUE_HIT_MIN_RAW
            and query_covered):
        return "unique_positive", questions[best_idx], best_score
    return "miss", questions[best_idx], best_score


def main() -> int:
    csv_path = ROOT / "data" / "faq" / "deli_faq.csv"
    rows = list(csv.DictReader(csv_path.open(encoding="utf-8")))
    questions = [r["问题"] for r in rows]
    tokenized = [preprocess_text(q) for q in questions]
    bm25 = BM25Okapi(tokenized)
    norm_index: dict[str, int] = {}
    for i, q in enumerate(questions):
        key = normalize_faq_question(q)
        if key and key not in norm_index:
            norm_index[key] = i

    should_hit = [
        ("猪肝", "猪肝多少钱？", "unique_positive"),
        ("猪肝多少钱", "猪肝多少钱？", "exact"),
        ("猪肝多少钱？", "猪肝多少钱？", "exact"),
        ("五香料汁多少钱", "五香料汁多少钱？", "exact"),
        ("猪头肉多少钱一斤？", "猪头肉多少钱一斤？", "exact"),
    ]
    # 「猪肝好吃吗/怎么保存」：语料可能无竞争正分，但多出来的词不在价目问句里 → 必须 Miss
    should_miss = ["鸡胗新鲜吗", "猪肝好吃吗", "猪肝怎么保存", "你好"]

    failed = 0
    print("SHOULD HIT")
    for query, expect_q, expect_via in should_hit:
        via, got, score = decide(query, questions, tokenized, bm25, norm_index)
        ok = via != "miss" and got == expect_q
        if expect_via == "exact":
            ok = ok and via == "exact"
        print(("OK" if ok else "FAIL"), via, f"{score:.3f}", query, "->", got)
        failed += int(not ok)

    print("SHOULD MISS")
    for query in should_miss:
        via, got, score = decide(query, questions, tokenized, bm25, norm_index)
        ok = via == "miss"
        print(("OK" if ok else "FAIL"), via, f"{score:.3f}", query, "->", got)
        failed += int(not ok)

    if failed:
        print(f"\nFAILED: {failed}")
        return 1
    print("\nALL PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
