# scripts/evaluation/calibration/sweep_minscore.py
"""
精排截断线(min_relevant_score) × partial 路由门限 的二维离线扫描。
零 DeepSeek 消耗：每题只走 embedding(免费/SF免费模型) + ParadeDB 召回 +
硅基流动 bge-reranker-v2-m3（SF 免费模型）各一次，精排用 min_score=0 拿回
全部原始分，之后所有阈值组合在本地纯数学重放。

背景：
  生产路由（service.py 三分支）：
    top1 精排分 >= min_relevant_score 才有块，confidence = top1 原始分；
    conf >= high(0.30)               -> rag 完整作答
    partial_th <= conf < high 且有块 -> partial_rag 部分可答
    其余                              -> fallback 硬兜底
  口语失配题 top1 分只有 0.005~0.03：min_score=.05 时全池被丢(conf=0)；
  即使把 min_score 降到 0，conf 恢复为 .005~.03，仍低于 partial=.10，
  所以必须两维联扫。

口径声明：本扫描全部走 DIRECT（原问题直查），不走四策略层
（策略选择是 DeepSeek 调用；且已证实 BACKTRACK 改写对账期类题有反向伤害）。
DIRECT 是对口语原句最友好的情形，晚间真实链路复评需复核结论。

用法：
  python scripts/evaluation/calibration/sweep_minscore.py
产物（results/）：
  minscore_sweep_raw_v3.json   每题精排 top5 原始分+块摘要
  minscore_sweep_grid_v3.csv   阈值网格权衡表
"""
from __future__ import annotations

import csv
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))))

from backend.config import get_settings
from backend.core.embeddings import get_embedder
from backend.core.knowledge_base import KnowledgeBaseClient
from backend.core.reranker import get_reranker

HERE = os.path.dirname(os.path.abspath(__file__))
QUESTIONS = os.path.join(HERE, "..", "datasets", "eval_questions_v3.json")
RAW_OUT = os.path.join(HERE, "..", "results", "minscore_sweep_raw_v3.json")
GRID_OUT = os.path.join(HERE, "..", "results", "minscore_sweep_grid_v3.csv")

HIGH_TH = 0.30                      # 现行高置信门限（sweep 已标定，不动）
MIN_SCORES = [0.05, 0.03, 0.02, 0.01, 0.0]
PARTIAL_THS = [0.10, 0.05, 0.03, 0.02]
RECALL_TOP_K = 50
RERANK_TOP_K = 5


def route(top1: float, ms: float, pt: float) -> str:
    """按生产三分支逻辑重放单题路由。"""
    has_block = top1 >= ms and top1 > 0
    conf = top1 if has_block else 0.0
    if conf >= HIGH_TH:
        return "rag"
    if conf >= pt and has_block:
        return "partial"
    return "fallback"


def main():
    settings = get_settings()
    tid = settings.default_tenant_id
    kb = KnowledgeBaseClient()
    emb = get_embedder()
    rr = get_reranker()

    questions = json.load(open(QUESTIONS, encoding="utf-8"))
    raw = []
    t_start = time.time()
    for i, item in enumerate(questions, 1):
        q = item["question"]
        try:
            vec = emb.encode_query(q)
            hits = kb.hybrid_search(
                query_text=q, query_embedding=vec, top_k=RECALL_TOP_K,
                tenant_id=tid, course_id=None)
            parents = kb.promote_to_parents(hits)
            ranked, _ = rr.rerank_with_confidence(
                q, parents, top_k=RERANK_TOP_K, min_score=0.0)
            tops = [{
                "score": round(float(d.score), 4),
                "source": d.metadata.get("source_name", "")[:60],
                "snippet": d.content[:180].replace("\n", " "),
            } for d in ranked]
        except Exception as e:
            tops = []
            print(f"[{i}/{len(questions)}] 失败 {q[:20]} | {type(e).__name__}: {str(e)[:120]}")
        raw.append({
            "id": item.get("id"),
            "question": q,
            "expected": item.get("expected_mode"),
            "category": item.get("category"),
            "qtype": item.get("qtype"),
            "style": item.get("style"),
            "key_facts": item.get("key_facts", []),
            "scores": [t["score"] for t in tops],
            "tops": tops,
        })
        if i % 20 == 0:
            print(f"[{i}/{len(questions)}] 用时 {time.time()-t_start:.0f}s")

    json.dump(raw, open(RAW_OUT, "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print(f"\n原始分已存: {RAW_OUT}")

    # ── 网格重放 ──────────────────────────────────────────────
    base = {}   # (ms, pt) -> 每题 mode
    grid_rows = []
    for ms in MIN_SCORES:
        for pt in PARTIAL_THS:
            if pt < ms and ms > 0:
                # min_score 高于 partial 门限时，(ms,pt] 区间无块，等价于 pt=ms，
                # 仍计算但意义不大；照算以呈现完整网格
                pass
            agg = {(e, m): 0 for e in ("rag", "either", "fallback")
                   for m in ("rag", "partial", "fallback")}
            modes = {}
            for r in raw:
                top1 = r["scores"][0] if r["scores"] else 0.0
                m = route(top1, ms, pt)
                modes[r["id"]] = m
                agg[(r["expected"], m)] += 1
            base[(ms, pt)] = modes

            n_rag = sum(1 for r in raw if r["expected"] == "rag")
            n_either = sum(1 for r in raw if r["expected"] == "either")
            n_fb = sum(1 for r in raw if r["expected"] == "fallback")
            cover_rag = agg[("rag", "rag")] + agg[("rag", "partial")]
            cover_either = agg[("either", "rag")] + agg[("either", "partial")]
            leak = agg[("fallback", "rag")] + agg[("fallback", "partial")]
            grid_rows.append({
                "min_score": ms, "partial_th": pt,
                "rag题_rag": agg[("rag", "rag")],
                "rag题_partial": agg[("rag", "partial")],
                "rag题_覆盖": cover_rag, "rag题_误拒": n_rag - cover_rag,
                "either_partial以上": cover_either,
                "红线_放行(风险)": leak,
                "红线_保守": n_fb - leak,
                "总rag作答": sum(1 for v in modes.values() if v == "rag"),
                "总partial作答": sum(1 for v in modes.values() if v == "partial"),
                "总兜底": sum(1 for v in modes.values() if v == "fallback"),
            })

    with open(GRID_OUT, "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(grid_rows[0].keys()))
        w.writeheader()
        w.writerows(grid_rows)

    # ── 控制台权衡表 ───────────────────────────────────────────
    print("\n" + "=" * 96)
    print("二维权衡表（HIGH=.30 固定；139道应答题 / 19道either / 22道红线full拒答）")
    print("=" * 96)
    print(f"{'min_score':>9} {'partial门限':>10} | {'应答覆盖':>8} {'误拒':>4} | "
          f"{'红线放行':>8} {'红线保守':>8} | {'总rag':>5} {'总partial':>8} {'总兜底':>6}")
    for r in grid_rows:
        flag = ""
        if r["min_score"] == 0.05 and abs(r["partial_th"] - 0.10) < 1e-9:
            flag = "  <- 现行"
        print(f"{r['min_score']:>9.2f} {r['partial_th']:>10.2f} | "
              f"{r['rag题_覆盖']:>8} {r['rag题_误拒']:>4} | "
              f"{r['红线_放行(风险)']:>8} {r['红线_保守']:>8} | "
              f"{r['总rag作答']:>5} {r['总partial作答']:>8} {r['总兜底']:>6}{flag}")
    print(f"\n网格表已存: {GRID_OUT}")

    # ── 相对现行基线的新增救回 / 新增红线风险 ─────────────────
    base_modes = base[(0.05, 0.10)]
    print("\n" + "=" * 96)
    print("相对现行(min_score=.05, partial=.10)，各参数组合的【新增救回】与【新增红线放行】")
    print("=" * 96)
    for ms in MIN_SCORES:
        for pt in PARTIAL_THS:
            if ms == 0.05 and abs(pt - 0.10) < 1e-9:
                continue
            modes = base[(ms, pt)]
            rescued = [r for r in raw
                       if r["expected"] == "rag"
                       and base_modes[r["id"]] == "fallback"
                       and modes[r["id"]] != "fallback"]
            risk = [r for r in raw
                    if r["expected"] == "fallback"
                    and base_modes[r["id"]] == "fallback"
                    and modes[r["id"]] != "fallback"]
            either_new = [r for r in raw
                          if r["expected"] == "either"
                          and base_modes[r["id"]] == "fallback"
                          and modes[r["id"]] != "fallback"]
            print(f"\n■ min_score={ms:.2f} partial={pt:.2f}："
                  f"新增救回应答题 {len(rescued)}，either新增 {len(either_new)}，"
                  f"新增红线放行 {len(risk)}")
            for r in rescued:
                print(f"   ✅[{r['category']:7s}|{r['style'][:4]}] top1={r['scores'][0] if r['scores'] else 0:.3f} "
                      f"{r['id']} {r['question'][:34]}")
            for r in risk:
                src = r["tops"][0]["source"][:28] if r["tops"] else "-"
                print(f"   ❗[红线 {r['category']:7s}] top1={r['scores'][0] if r['scores'] else 0:.3f} "
                      f"{r['id']} {r['question'][:30]} | 块:{src}")

    print(f"\n总用时 {time.time()-t_start:.0f}s")


if __name__ == "__main__":
    main()
