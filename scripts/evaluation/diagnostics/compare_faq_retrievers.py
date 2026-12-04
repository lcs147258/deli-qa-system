# -*- coding: utf-8 -*-
"""
FAQ 通道检索方案对照实验：BM25 + jieba  vs  Embedding(bge-small-zh)

为什么要做这个实验
------------------
FAQ 热路径现在用 BM25，理由是「纯统计、不需要模型推理」。但项目里没有留下任何
对照数据支撑这个选择。本脚本在同一批样本上跑两种方案，给出可引用的数字。

比较什么
--------
1. 效果：在**相同误放行预算**下，谁的召回高（不是各报各的准确率，那样没法比）
2. 延迟：单次 query 的耗时（BM25 的核心优势在这）
3. 成本：首次入库编码时间、模型常驻内存

样本与 calibrate_faq_threshold.py 完全一致（直接复用其构造函数），保证可比：
  SELF + POS_VAR              正样本，期望命中
  HARD_NEG                    困难负样本，期望转 RAG（唯一有区分力的一类）

注意
----
- embedding 的分数是余弦相似度（0~1），与 BM25 的 softmax 概率**尺度完全不同，
  阈值必须各自重新扫描，不能沿用 0.85**。
- 本脚本只做对照，不改任何线上代码。

用法
----
python scripts/evaluation/diagnostics/compare_faq_retrievers.py
python scripts/evaluation/diagnostics/compare_faq_retrievers.py --dump logs/faq_retriever_compare.csv
"""

import argparse
import csv
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts", "evaluation", "calibration"))

from backend.faq.preprocess import preprocess_text          # noqa: E402
from backend.faq.slot_guard import consistent               # noqa: E402
from calibrate_faq_threshold import build_samples           # noqa: E402
from rank_bm25 import BM25Okapi                             # noqa: E402

FAQ_CSV = os.path.join(ROOT, "data", "faq", "deli_faq.csv")


def softmax(x):
    e = np.exp(x - np.max(x))
    return e / np.sum(e)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--faq", default=FAQ_CSV)
    ap.add_argument("--model", default="E:/edurag_models/bge-small-zh-v1.5")
    ap.add_argument("--dump", default=None)
    args = ap.parse_args()

    with open(args.faq, encoding="utf-8-sig") as f:
        rows = [r for r in csv.reader(f) if len(r) > 2][1:]
    corpus = [r[1] for r in rows]

    samples = build_samples([(r[0], r[1], r[2]) for r in rows])
    pos = [s["text"] for s in samples if s["group"] in ("SELF", "POS_VAR")]
    hard = [s["text"] for s in samples if s["group"] == "HARD_NEG"]
    print(f"语料 {len(corpus)} 条 | 正样本 {len(pos)} | 困难负样本 {len(hard)}\n")

    # ── 方案 A：BM25 ────────────────────────────────────────────
    t0 = time.perf_counter()
    bm25 = BM25Okapi([preprocess_text(q) for q in corpus])
    t_bm25_build = time.perf_counter() - t0

    def bm25_scores(q):
        return softmax(bm25.get_scores(preprocess_text(q)))

    # ── 方案 B：Embedding ───────────────────────────────────────
    from sentence_transformers import SentenceTransformer

    t0 = time.perf_counter()
    model = SentenceTransformer(args.model, device="cpu")
    t_emb_load = time.perf_counter() - t0

    t0 = time.perf_counter()
    doc_vec = model.encode(corpus, batch_size=32, normalize_embeddings=True,
                           show_progress_bar=False)
    t_emb_build = time.perf_counter() - t0

    def emb_scores(q):
        v = model.encode([q], normalize_embeddings=True, show_progress_bar=False)[0]
        return doc_vec @ v  # 余弦相似度（已归一化）

    # ── 打分：同时记录 top1 命中了哪条（槽位校验要用）────────────
    print("打分中……")

    def bm25_top1(q):
        p = softmax(bm25.get_scores(preprocess_text(q)))
        i = int(p.argmax())
        return float(p[i]), corpus[i]

    def emb_top1(q):
        v = model.encode([q], normalize_embeddings=True, show_progress_bar=False)[0]
        sims = doc_vec @ v
        i = int(sims.argmax())
        return float(sims[i]), corpus[i]

    def collect(queries, fn):
        return [(s, h, q) for q in queries for s, h in [fn(q)]]

    pos_bm = collect(pos, bm25_top1)
    hard_bm = collect(hard, bm25_top1)
    pos_emb = collect(pos, emb_top1)
    hard_emb = collect(hard, emb_top1)

    def passed(records, t, guard):
        """返回该阈值下被放行的比例（guard=True 时叠加槽位一致性校验）。"""
        n = 0
        for s, h, q in records:
            if s >= t and (not guard or consistent(q, h)):
                n += 1
        return n / len(records)

    if args.dump:
        os.makedirs(os.path.dirname(args.dump), exist_ok=True)
        with open(args.dump, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f)
            w.writerow(["query", "group", "bm25_score", "bm25_hit", "bm25_slot_ok",
                        "emb_score", "emb_hit", "emb_slot_ok"])
            for q, a, b in zip(pos, pos_bm, pos_emb):
                w.writerow([q, "POS", round(a[0], 4), a[1], consistent(q, a[1]),
                            round(b[0], 4), b[1], consistent(q, b[1])])
            for q, a, b in zip(hard, hard_bm, hard_emb):
                w.writerow([q, "HARD_NEG", round(a[0], 4), a[1], consistent(q, a[1]),
                            round(b[0], 4), b[1], consistent(q, b[1])])
        print(f"明细已导出：{args.dump}\n")

    # ── 效果对比：相同误放行预算下比召回 ──────────────────────────
    def best_at_budget(pr, hr, budget, guard):
        """在 误放行率 <= budget 的前提下，取召回最高的阈值。"""
        best = (0.0, None, None)
        for t in np.arange(0.0, 1.001, 0.005):
            fpr = passed(hr, t, guard)
            if fpr <= budget:
                rec = passed(pr, t, guard)
                if rec > best[0]:
                    best = (rec, float(t), fpr)
        return best

    def fmt(pair):
        rec, t, _f = pair
        return f"{rec:.1%} @ {t:.2f}" if t is not None else "无可行阈值"

    print("── 相同误放行预算下的召回（越高越好）──")
    print(f"{'预算':<8}{'BM25':>16}{'BM25+校验':>16}{'Embedding':>16}{'Emb+校验':>16}")
    for budget in (0.02, 0.03, 0.05, 0.10, 0.20):
        print(f"{budget:<8.0%}"
              f"{fmt(best_at_budget(pos_bm, hard_bm, budget, False)):>16}"
              f"{fmt(best_at_budget(pos_bm, hard_bm, budget, True)):>16}"
              f"{fmt(best_at_budget(pos_emb, hard_emb, budget, False)):>16}"
              f"{fmt(best_at_budget(pos_emb, hard_emb, budget, True)):>16}")

    # ── 各方案在几个代表阈值上的表现 ─────────────────────────────
    print("\n── 代表阈值上的表现（召回 / 误放行）──")
    print(f"{'阈值':<8}{'BM25':>18}{'BM25+校验':>18}{'Embedding':>18}{'Emb+校验':>18}")
    for t in (0.78, 0.80, 0.85, 0.88, 0.90, 0.92):
        row = f"{t:<8.2f}"
        for pr, hr, gd in ((pos_bm, hard_bm, False), (pos_bm, hard_bm, True),
                           (pos_emb, hard_emb, False), (pos_emb, hard_emb, True)):
            row += f"{passed(pr,t,gd):>8.1%}/{passed(hr,t,gd):<8.1%}"
        print(row)

    # ── 级联：BM25 初筛命中 → 交 embedding 复核 ──────────────────
    # 动机：换掉 BM25 要付常驻内存/外部依赖的代价，那么能不能只让 embedding
    # 处理「BM25 已经命中、但拿不准」的那一小撮，其余仍走零成本路径？
    # 这里测 AND 级联：两道都放行才算命中（复核 = 压误放行）。
    print("\n── 级联：BM25@0.80 初筛命中后，交 embedding 复核（AND）──")
    print(f"{'复核阈值':<10}{'召回':>10}{'误放行':>10}{'embedding调用率':>18}")

    def _ok(rec, hit_q, t, guard):
        s, h, q = rec
        return s >= t and (not guard or consistent(q, h))

    for t2 in (0.85, 0.88, 0.90, 0.92):
        n_p = sum(1 for b, e in zip(pos_bm, pos_emb)
                  if _ok(b, None, 0.80, True) and _ok(e, None, t2, True))
        n_h = sum(1 for b, e in zip(hard_bm, hard_emb)
                  if _ok(b, None, 0.80, True) and _ok(e, None, t2, True))
        called = (sum(1 for b in pos_bm if _ok(b, None, 0.80, True))
                  + sum(1 for b in hard_bm if _ok(b, None, 0.80, True)))
        call_rate = called / (len(pos_bm) + len(hard_bm))
        print(f"{t2:<10.2f}{n_p/len(pos_bm):>10.1%}{n_h/len(hard_bm):>10.1%}"
              f"{call_rate:>18.1%}")

    # ── 分布概览 ────────────────────────────────────────────────
    print("\n── 分数分布 ──")
    print(f"{'':<12}{'正样本 p10/p50/p90':>26}{'负样本 p50/p90/max':>26}")
    for name, p, h in (("BM25", pos_bm, hard_bm), ("Embedding", pos_emb, hard_emb)):
        ps = np.array([x[0] for x in p]); hs = np.array([x[0] for x in h])
        print(f"{name:<12}"
              f"{np.percentile(ps,10):>8.3f}{np.percentile(ps,50):>9.3f}{np.percentile(ps,90):>9.3f}"
              f"{np.percentile(hs,50):>9.3f}{np.percentile(hs,90):>9.3f}{hs.max():>8.3f}")

    # ── 延迟 ────────────────────────────────────────────────────
    probe = pos[:60]
    t0 = time.perf_counter()
    for q in probe:
        bm25_scores(q)
    t_bm_q = (time.perf_counter() - t0) / len(probe) * 1000

    t0 = time.perf_counter()
    for q in probe:
        emb_scores(q)
    t_emb_q = (time.perf_counter() - t0) / len(probe) * 1000

    print("\n── 成本 ──")
    print(f"{'':<16}{'BM25':>14}{'Embedding':>14}")
    print(f"{'建索引':<16}{t_bm25_build*1000:>13.1f}ms{t_emb_load*1000:>13.0f}ms(含加载模型)")
    print(f"{'语料编码':<16}{'—':>14}{t_emb_build*1000:>13.0f}ms")
    print(f"{'单次查询':<16}{t_bm_q:>13.2f}ms{t_emb_q:>13.2f}ms")
    print(f"\n  单次查询相差 {t_emb_q / max(t_bm_q, 1e-9):.0f} 倍（CPU，bge-small-zh 512 维）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
