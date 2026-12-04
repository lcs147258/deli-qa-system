# -*- coding: utf-8 -*-
"""
FAQ 两道闸门（BM25+槽位校验 → embedding 复核）容器内端到端验证。

和 compare_faq_retrievers.py 的区别
----------------------------------
那个脚本是**离线对照实验**：自己读 CSV、自己建 BM25Okapi、自己调 SentenceTransformer，
验证的是「方案值不值」。本脚本验证的是**线上代码真的按设计跑了**：
  - 直接实例化生产对象 backend.faq.bm25_search.BM25Search
  - 语料来自容器内的 MySQL（经 Redis 缓存），不是 CSV 快照
  - 走的是 search() 里那三道闸门的真实代码路径

为什么要跑在容器里
------------------
生效配置是 .env.docker，本地模型路径是 /models/edurag_models/...（挂载进来的）。
在宿主机跑会读到 .env.local 的 E:/ 路径，测的不是同一套东西。

安全处理（重要）
----------------
- 关掉答案缓存读取：否则被缓存过的 query 会直接短路返回，测不到闸门。
- 关掉答案回写：否则误放行的困难负样本会把错误答案写进生产 Redis 缓存。
  这两步只在测试进程内生效，不影响服务本身的容器。

用法（容器已 rebuild 后）
------------------------
docker exec edurag-web python scripts/evaluation/diagnostics/verify_faq_cascade.py
docker exec edurag-web python scripts/evaluation/diagnostics/verify_faq_cascade.py --min-score 0.90
"""

import argparse
import csv
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts", "evaluation", "calibration"))

FAQ_CSV = os.path.join(ROOT, "data", "faq", "deli_faq.csv")


def rss_mb():
    """当前进程常驻内存（MB），用来量模型加载的代价。"""
    try:
        with open("/proc/self/status", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024.0
    except Exception:
        pass
    return -1.0


def build_queries():
    """复用标定脚本的样本构造，保证和之前所有 FAQ 实验口径一致。"""
    from calibrate_faq_threshold import build_samples
    with open(FAQ_CSV, encoding="utf-8-sig") as f:
        rows = [r for r in csv.reader(f) if len(r) > 2][1:]
    samples = build_samples([(r[0], r[1], r[2]) for r in rows])
    pos = [s["text"] for s in samples if s["group"] in ("SELF", "POS_VAR")]
    hard = [s["text"] for s in samples if s["group"] == "HARD_NEG"]
    # 去重保序
    pos = list(dict.fromkeys(pos))
    hard = list(dict.fromkeys(hard))
    return pos, hard


def run(bm, queries, label):
    """跑一批 query，返回 (命中数, 耗时列表)。命中 = 返回了 FAQ 答案。"""
    hit, costs = 0, []
    for q in queries:
        t0 = time.perf_counter()
        ans, need_rag = bm.search(q)
        costs.append((time.perf_counter() - t0) * 1000)
        if ans and not need_rag:
            hit += 1
    costs.sort()
    n = len(costs)
    p50 = costs[n // 2] if n else 0.0
    p95 = costs[int(n * 0.95)] if n else 0.0
    print(f"    {label:<22} 命中 {hit}/{n}  "
          f"({hit / n * 100:.1f}%)   p50={p50:.2f}ms p95={p95:.2f}ms")
    return hit, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-score", type=float, default=None,
                    help="覆盖配置里的复核阈值，用于扫点；不给则用 .env 的值")
    ap.add_argument("--dump", default=None, help="逐条结果导出 CSV")
    args = ap.parse_args()

    from backend.config import get_settings
    from backend.faq.bm25_search import BM25Search
    from backend.faq.mysql_client import MySQLClient
    from backend.faq.redis_client import RedisClient

    s = get_settings()
    print(f"配置：threshold={s.faq_bm25_threshold} slot_guard={s.faq_slot_guard} "
          f"emb_confirm={s.faq_embedding_confirm} min_score={s.faq_embedding_min_score}")

    redis_c, mysql_c = RedisClient(), MySQLClient()
    bm = BM25Search(redis_c, mysql_c)
    if not bm.available:
        print("FAQ 通道不可用（MySQL 没连上或语料为空），无法验证")
        return

    # ── 安全措施：只在测试进程内关掉答案缓存的读与写 ──
    redis_c.get_answer = lambda _q: None
    redis_c.set_data = lambda *_a, **_k: None

    print(f"语料：{len(bm.original_questions)} 条（来自 MySQL，不是 CSV 快照）")
    pos, hard = build_queries()
    print(f"样本：正样本 {len(pos)} 条 / 困难负样本 {len(hard)} 条\n")

    rss0 = rss_mb()

    # ── 基线：现状（BM25 + 槽位校验）──
    bm.emb_confirm = False
    print("  [基线] BM25(0.80) + 槽位校验")
    pos_hit0, pos_n = run(bm, pos, "正样本召回")
    hard_hit0, hard_n = run(bm, hard, "困难负样本误放行")

    # ── 级联：加 embedding 复核 ──
    if args.min_score is not None:
        bm.emb_min_score = args.min_score
    bm.emb_confirm = True
    print(f"\n  [级联] + embedding 复核 (min_score={bm.emb_min_score})")

    t0 = time.perf_counter()
    mat = bm._ensure_emb_matrix()
    load_ms = (time.perf_counter() - t0) * 1000
    rss1 = rss_mb()
    if mat is None:
        print("    embedding 模型不可用 → 已按设计放行（降级到基线），验证中止")
        return
    print(f"    模型加载：语料编码 {load_ms:.0f}ms，矩阵 {mat.shape}，"
          f"常驻内存 {rss0:.0f}MB → {rss1:.0f}MB（+{rss1 - rss0:.0f}MB）")

    pos_hit1, _ = run(bm, pos, "正样本召回")
    hard_hit1, _ = run(bm, hard, "困难负样本误放行")

    # ── 复核触发率：有多少 query 真的走到了 embedding 那一道 ──
    reached = sum(1 for q in pos + hard if _reached_emb(bm, q))
    print(f"\n    复核触发率：{reached}/{pos_n + hard_n} "
          f"({reached / (pos_n + hard_n) * 100:.1f}%)  "
          f"—— 只有走到第二道的 query 才付出模型开销")

    print("\n  结论对比")
    print(f"    正样本召回      {pos_hit0 / pos_n * 100:5.1f}%  →  {pos_hit1 / pos_n * 100:5.1f}%")
    print(f"    困难负样本误放行 {hard_hit0 / hard_n * 100:5.1f}%  →  {hard_hit1 / hard_n * 100:5.1f}%")

    if args.dump:
        _dump(bm, pos, hard, args.dump)
        print(f"\n逐条结果已导出：{args.dump}")


def _reached_emb(bm, q):
    """判断该 query 是否通过了前两道闸（分数达标 + 槽位一致）。"""
    from backend.faq.preprocess import preprocess_text
    from backend.faq.slot_guard import consistent
    try:
        scores = bm._softmax(bm.bm25.get_scores(preprocess_text(q)))
        idx = int(scores.argmax())
        if float(scores[idx]) < bm.threshold:
            return False
        return consistent(q, bm.original_questions[idx])
    except Exception:
        return False


def _dump(bm, pos, hard, path):
    """逐条导出：基线是否放行、级联是否放行、余弦相似度。"""
    from backend.faq.preprocess import preprocess_text
    scores_all = {}
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["group", "query", "baseline_pass", "cascade_pass", "sim", "hit_question"])
        for group, qs in (("POS", pos), ("HARD_NEG", hard)):
            for q in qs:
                sim, hitq = "", ""
                try:
                    sc = bm._softmax(bm.bm25.get_scores(preprocess_text(q)))
                    idx = int(sc.argmax())
                    hitq = bm.original_questions[idx]
                    m = bm._ensure_emb_matrix()
                    if m is not None:
                        import numpy as np
                        v = np.asarray(bm._emb.encode_query(q), dtype=np.float32)
                        sim = round(float(m[idx] @ v), 4)
                except Exception:
                    pass
                bm.emb_confirm = False
                _, need0 = bm.search(q)
                bm.emb_confirm = True
                _, need1 = bm.search(q)
                w.writerow([group, q, "Y" if not need0 else "N",
                            "Y" if not need1 else "N", sim, hitq])
    del scores_all


if __name__ == "__main__":
    main()
