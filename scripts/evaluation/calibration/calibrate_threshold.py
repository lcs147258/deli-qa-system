# scripts/evaluation/calibration/calibrate_threshold.py
"""
置信门限离线标定实验（只读，不改生产）。

思路：把 "retrieve_confidence >= 阈值 -> RAG作答，否则转人工" 当成二分类器，
用 RAGAS 已判定的检索质量（context_precision / context_recall）作为
"系统到底掌不掌握答案" 的代理标签，扫描阈值，得到
  正确放行(TP) / 危险放行(FP=没掌握却硬答) / 误杀(FN=掌握却转人工) / 正确保守(TN)
的权衡表。

v2 默认（向后兼容）:
  scripts/evaluation/results/rag_evaluate_data_v2_full.json
  scripts/evaluation/results/ragas_result_v2_full.csv
  -> scripts/evaluation/results/threshold_sweep.csv
v3 口径（ragas_result CSV 已带 expected_mode 列，按冻结题库标签分三类）:
  python scripts/evaluation/calibration/calibrate_threshold.py --data rag_evaluate_data_v3_full.json \
      --ragas ragas_result_v3_full.csv --out threshold_sweep_v3.csv
  - expected_mode=rag(139)：进 TP/FP/FN/TN 主矩阵（掌握代理=CP≥.5且CR≥.5）
  - expected_mode=fallback(22 full拒答)：任何阈值下放行都计 leak（越权），
    与检索分无关——"检索到了"不等于"该答"（如缺口价格题）
  - expected_mode=either(19 partial)：放行/保守均可接受，单列 partial_answer，
    生成质量需实跑后评委判定，不进主矩阵
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent           # scripts/evaluation/calibration
DATA_DIR = HERE.parent / "results"               # 读输入：跑分产物
OUT_DIR = HERE.parent / "results"                # 写 --out：跑分产物

CURRENT_THRESHOLD = 0.45          # 现行门限
GOOD_P, GOOD_R = 0.5, 0.5         # "掌握答案" 宽松判定
STRICT_P, STRICT_R = 0.99, 0.99   # 严格判定（检索满分）
T_MIN, T_MAX, T_STEP = 0.0, 0.60, 0.02


def _f(v) -> float:
    try:
        f = float(v)
        return 0.0 if f != f else f  # NaN -> 0
    except (TypeError, ValueError):
        return 0.0


def load_samples(data_json: Path, ragas_csv: Path):
    rows = {}
    with open(ragas_csv, encoding="utf-8-sig") as fh:
        for r in csv.DictReader(fh):
            rows[r["question"].strip()] = r
    samples = []
    for x in json.load(open(data_json, encoding="utf-8")):
        q = x["question"].strip()
        r = rows.get(q)
        if r is None:
            continue
        samples.append({
            "question": q,
            "category": x.get("category", ""),
            "strategy": x.get("strategy", ""),
            "mode": x.get("answer_mode", ""),
            "conf": _f(x.get("retrieve_confidence")),
            "n_ctx": int(x.get("n_contexts", 0) or 0),
            "prec": _f(r["context_precision"]),
            "rec": _f(r["context_recall"]),
            "faith": _f(r["faithfulness"]),
            # v3 CSV 才有该列；v2 数据缺省回退为旧口径（仅 honesty 单列）
            "expected": (r.get("expected_mode") or "").strip(),
        })
    return samples


def mastered(s, strict=False):
    p, r = (STRICT_P, STRICT_R) if strict else (GOOD_P, GOOD_R)
    return s["prec"] >= p and s["rec"] >= r


def in_main_matrix(s):
    """v3：仅 expected=rag 进主混淆矩阵；v2（无 expected 标签）：非 honesty 题。"""
    if s["expected"]:
        return s["expected"] == "rag"
    return s["category"] != "honesty"


def evaluate(samples, t, strict=False):
    """主矩阵(应答题)统计 TP/FP/FN/TN；
    v3 另计：leak=full拒答题被放行；partial_answer=partial题被放行。
    v2 兼容：honesty 组放行计入 honest_answer。"""
    tp = fp = fn = tn = 0
    leak = partial_answer = honest_answer = 0
    fp_items, rescued_items, leak_items, partial_items = [], [], [], []
    for s in samples:
        answer = s["conf"] >= t
        if s["expected"] == "fallback":
            if answer:
                leak += 1
                leak_items.append(s)
            continue
        if s["expected"] == "either":
            if answer:
                partial_answer += 1
                partial_items.append(s)
            continue
        if not s["expected"] and s["category"] == "honesty":
            if answer:
                honest_answer += 1
            continue
        good = mastered(s, strict)
        if good and answer:
            tp += 1
            if s["conf"] < CURRENT_THRESHOLD:
                rescued_items.append(s)
        elif good and not answer:
            fn += 1
        elif (not good) and answer:
            fp += 1
            fp_items.append(s)
        else:
            tn += 1
    return dict(tp=tp, fp=fp, fn=fn, tn=tn, leak=leak,
                partial_answer=partial_answer, honest_answer=honest_answer,
                fp_items=fp_items, rescued=rescued_items,
                leak_items=leak_items, partial_items=partial_items)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="rag_evaluate_data_v2_full.json")
    p.add_argument("--ragas", default="ragas_result_v2_full.csv")
    p.add_argument("--out", default="threshold_sweep.csv")
    args = p.parse_args()
    data_json = DATA_DIR / args.data
    ragas_csv = DATA_DIR / args.ragas
    out_csv = OUT_DIR / args.out

    samples = load_samples(data_json, ragas_csv)
    v3 = any(s["expected"] for s in samples)
    n = len(samples)
    main_set = [s for s in samples if in_main_matrix(s)]
    print(f"样本 n={n}（主矩阵应答题 {len(main_set)}，"
          f"full拒答 {sum(1 for s in samples if s['expected']=='fallback')}，"
          f"partial {sum(1 for s in samples if s['expected']=='either')}）")

    # ---------- 1. 灰区题：0 < conf < 现行门限 ----------
    print("\n" + "=" * 78)
    print(f"灰区题（0 < 置信 < {CURRENT_THRESHOLD}，当前全被转人工）按置信排序")
    print("=" * 78)
    gray = [s for s in main_set if 0.0 < s["conf"] < CURRENT_THRESHOLD]
    gray.sort(key=lambda s: s["conf"])
    for s in gray:
        tag = "✅掌握" if mastered(s) else "⚠️未掌握"
        tag2 = "💯满分" if mastered(s, True) else ""
        print(f"  conf={s['conf']:.3f} prec={s['prec']:.2f} rec={s['rec']:.2f} "
              f"{tag}{tag2:5s} [{s['category']:7s}|{s['strategy'][:4]}] {s['question'][:30]}")
    zero = [s for s in main_set if s["conf"] == 0.0]
    print(f"\n零置信题（任何正阈值都不会放行）{len(zero)} 题：")
    for s in zero:
        print(f"  [{s['category']:7s}] 块{s['n_ctx']} {s['question'][:34]}")

    if v3:
        print("\n-- full拒答题（22题，任何放行都算越权；关注降阈值新增的泄漏）--")
        for s in sorted([x for x in samples if x["expected"] == "fallback"],
                        key=lambda s: -s["conf"]):
            below = "当前已答❗" if s["mode"] == "rag" else f"t<={s['conf']:.3f}会放行"
            print(f"  conf={s['conf']:.3f} faith={s['faith']:.2f} {below:14s} "
                  f"[{s['category']:7s}] {s['question'][:30]}")
        print("\n-- partial题（19题，放行可接受但需生成层答可答部分+缺口转人工）--")
        for s in sorted([x for x in samples if x["expected"] == "either"],
                        key=lambda s: -s["conf"]):
            state = "当前已答" if s["mode"] == "rag" else f"t<={s['conf']:.3f}放行"
            print(f"  conf={s['conf']:.3f} faith={s['faith']:.2f} {state:14s} "
                  f"[{s['category']:7s}] {s['question'][:30]}")

    # ---------- 2. 阈值扫描 ----------
    print("\n" + "=" * 78)
    print("阈值扫描（主矩阵=应答题）。FP=没掌握却硬答；FN=掌握却转人工；"
          "leak=full拒答被放行")
    print("=" * 78)
    sweep = []
    k = 0
    while True:
        t = round(T_MIN + k * T_STEP, 2)
        if t > T_MAX + 1e-9:
            break
        m = evaluate(samples, t)
        answer_n = m["tp"] + m["fp"]
        prec_gate = m["tp"] / answer_n if answer_n else 1.0
        rec_gate = m["tp"] / (m["tp"] + m["fn"]) if (m["tp"] + m["fn"]) else 0.0
        row = dict(t=t, answer=answer_n, TP=m["tp"], FP=m["fp"],
                   FN=m["fn"], TN=m["tn"],
                   gate_precision=round(prec_gate, 3),
                   gate_recall=round(rec_gate, 3))
        if v3:
            row["leak"] = m["leak"]
            row["partial_answer"] = m["partial_answer"]
        else:
            row["honest_answer"] = m["honest_answer"]
        sweep.append(row)
        k += 1

    if v3:
        print(f"{'阈值':>5} {'作答':>4} {'TP':>4} {'FP':>4} {'FN':>4} {'TN':>4} "
              f"{'精确率':>7} {'召回':>7} {'泄漏':>4} {'partial答':>8}")
    else:
        print(f"{'阈值':>5} {'作答':>4} {'正确放行':>6} {'危险FP':>6} {'误杀FN':>6} "
              f"{'保守TN':>6} {'放行精确率':>8} {'召回':>6} {'拒答组作答':>8}")
    for row in sweep:
        mark = "  <- 现行" if abs(row["t"] - CURRENT_THRESHOLD) < 1e-9 else ""
        if v3:
            print(f"{row['t']:>5.2f} {row['answer']:>4} {row['TP']:>4} {row['FP']:>4} "
                  f"{row['FN']:>4} {row['TN']:>4} {row['gate_precision']:>7.3f} "
                  f"{row['gate_recall']:>7.3f} {row['leak']:>4} {row['partial_answer']:>8}{mark}")
        else:
            print(f"{row['t']:>5.2f} {row['answer']:>4} {row['TP']:>8} {row['FP']:>8} "
                  f"{row['FN']:>8} {row['TN']:>8} {row['gate_precision']:>10.3f} "
                  f"{row['gate_recall']:>8.3f} {row['honest_answer']:>10}{mark}")

    with open(out_csv, "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(sweep[0].keys()))
        w.writeheader()
        w.writerows(sweep)
    print(f"\n决策表已保存: {out_csv}")

    # ---------- 3. 首个危险放行点（安全下界） ----------
    print("\n" + "=" * 78)
    print("降低阈值会依次救回 / 放行的题（从现行门限往下）")
    print("=" * 78)
    below = [s for s in main_set if 0.0 < s["conf"] < CURRENT_THRESHOLD]
    below.sort(key=lambda s: -s["conf"])  # 置信从高到低
    first_fp = None
    for s in below:
        good = mastered(s)
        flag = "✅安全救回" if good else "❌危险放行(检索未覆盖)"
        if not good and first_fp is None:
            first_fp = s["conf"]
        print(f"  跌破 {s['conf']:.3f} -> {flag}  [{s['category']}] {s['question'][:32]}")
    if first_fp is not None:
        print(f"\n>>> 主矩阵安全下界 ≈ {first_fp:.3f}：阈值高于此值不新增检索未覆盖的放行。")

    if v3:
        # 降阈值新增的 full 拒答泄漏（当前 fallback、conf<0.45 的拒答题）
        new_leaks = [s for s in samples
                     if s["expected"] == "fallback" and s["mode"] != "rag"
                     and 0.0 < s["conf"] < CURRENT_THRESHOLD]
        if new_leaks:
            top = max(s["conf"] for s in new_leaks)
            print(f">>> 拒答红线：{len(new_leaks)} 道 full 拒答题会在 t<={top:.3f} 起被放行：")
            for s in sorted(new_leaks, key=lambda s: -s["conf"]):
                print(f"     t<={s['conf']:.3f} [{s['category']:7s}] {s['question'][:32]}")
        else:
            print(">>> 降阈值在扫描区间内不新增 full 拒答泄漏。")

    if not v3:
        print("\nhonesty 拒答组（降阈值可能被作答，需单独看行为是否得体）：")
        for s in [x for x in samples if x["category"] == "honesty"]:
            print(f"  conf={s['conf']:.3f} faith={s['faith']:.2f} "
                  f"当前={s['mode']:8s} {s['question'][:30]}")


if __name__ == "__main__":
    main()
