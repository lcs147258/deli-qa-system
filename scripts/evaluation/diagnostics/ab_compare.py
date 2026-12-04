# scripts/evaluation/diagnostics/ab_compare.py
"""
两次评估实验的 A/B 配对对比（用于门限标定等单变量实验）。

配对单元 = 同一道 question。对每题比较：
  1) 检索是否发生变化（strategy / confidence / context_list 任一不同）
     —— 策略选择器 temp=0.1 等链路随机性导致的"抖动污染"，与实验变量无关，单独隔离；
  2) 作答模式翻转（fallback->rag = 救回 / rag->fallback / 不变）；
  3) RAGAS 四指标逐题差值。

分组口径：
  clean_rescue : 检索完全相同 + fallback->rag（纯门限效果，实验主结论只认这组）
  clean_same  : 检索完全相同 + 模式不变（用于估计评委重打分的噪声地板）
  jitter_*    : 检索结果变了（列出明细，归因时剔除或单独报告）

用法:
  python scripts/evaluation/diagnostics/ab_compare.py
  python scripts/evaluation/diagnostics/ab_compare.py --base v2_full --exp v2_full_t026
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent.parent / "results"  # 跑分产物目录
METRICS = ["faithfulness", "answer_relevancy",
           "context_precision", "context_recall"]
METRIC_CN = {
    "faithfulness": "忠实度", "answer_relevancy": "相关性",
    "context_precision": "检索精确", "context_recall": "检索召回",
}
CONF_EPS = 0.005  # reranker 分数视为相同的容差


def load_arm(tag: str):
    data_f = HERE / f"rag_evaluate_data_{tag}.json"
    ragas_f = HERE / f"ragas_result_{tag}.csv"
    data = {x["question"].strip(): x
            for x in json.load(open(data_f, encoding="utf-8"))}
    ragas = pd.read_csv(ragas_f, encoding="utf-8-sig")
    ragas["question"] = ragas["question"].str.strip()
    scores = {r["question"]: r for _, r in ragas.iterrows()}
    return data, scores


def arm_diff(a: dict, b: dict) -> tuple[list[str], list[str]]:
    """返回(硬变化, 软漂移)。
    硬变化=实际喂给生成/评委的检索块变了（混淆实验变量，判 jitter）；
    软漂移=策略标签/置信小幅变化但块内容相同（不影响作答，仅标注）。"""
    hard, soft = [], []
    if a.get("context_list") != b.get("context_list"):
        na, nb = len(a.get("context_list", [])), len(b.get("context_list", []))
        hard.append(f"上下文 {na}块->{nb}块")
    ca, cb = float(a.get("retrieve_confidence", 0)), float(b.get("retrieve_confidence", 0))
    if abs(ca - cb) > CONF_EPS:
        (hard if abs(ca - cb) > 0.05 else soft).append(f"置信 {ca:.3f}->{cb:.3f}")
    if a.get("strategy") != b.get("strategy"):
        soft.append(f"策略 {a.get('strategy')}->{b.get('strategy')}")
    return hard, soft


def mean(df: pd.DataFrame, col: str):
    s = pd.to_numeric(df[col], errors="coerce").dropna()
    return round(float(s.mean()), 4) if len(s) else None


def fmt(v):
    return "NaN" if v is None else f"{v:.3f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="v2_full", help="基线 tag")
    ap.add_argument("--exp", default="v2_full_t026", help="实验组 tag")
    args = ap.parse_args()

    base_data, base_sc = load_arm(args.base)
    exp_data, exp_sc = load_arm(args.exp)
    questions = [q for q in base_data if q in exp_data]
    missing = set(base_data) ^ set(exp_data)
    print(f"配对 {len(questions)} 题（基线 {len(base_data)} / 实验 {len(exp_data)}）"
          + (f"；⚠️ 未配对 {missing}" if missing else ""))

    rows = []
    for q in questions:
        a, b = base_data[q], exp_data[q]
        hard, soft = arm_diff(a, b)
        ma, mb = a.get("answer_mode"), b.get("answer_mode")
        if hard:
            bucket = "jitter"
        elif ma == "fallback" and mb == "rag":
            bucket = "clean_rescue"
        elif ma == mb:
            bucket = "clean_same"
        elif ma == "rag" and mb == "fallback":
            bucket = "clean_dropped"
        else:
            bucket = "jitter"
        row = dict(question=q, category=a.get("category", ""),
                   bucket=bucket, mode_a=ma, mode_b=mb,
                   conf_a=a.get("retrieve_confidence"),
                   conf_b=b.get("retrieve_confidence"),
                   hard_diffs="; ".join(hard),
                   soft_drift="; ".join(soft))
        for m in METRICS:
            va = float(base_sc[q][m]) if q in base_sc else float("nan")
            vb = float(exp_sc[q][m]) if q in exp_sc else float("nan")
            row[m + "_a"] = round(va, 4)
            row[m + "_b"] = round(vb, 4)
            row[m + "_d"] = round(vb - va, 4)
        rows.append(row)

    df = pd.DataFrame(rows)
    out_csv = HERE / f"ab_{args.exp}_vs_{args.base}.csv"
    df.to_csv(out_csv, index=False, encoding="utf-8-sig")

    # ---------- 总览桶分布 ----------
    print("\n" + "=" * 70)
    print("配对分桶")
    print("=" * 70)
    for bk, desc in [
        ("clean_rescue", "检索未变 + 转人工->作答（纯门限救回）"),
        ("clean_same", "检索/模式均未变（重打分，噪声地板）"),
        ("clean_dropped", "检索未变但 作答->转人工（异常，需查）"),
        ("jitter", "检索结果变化（抖动污染，归因需剔除）"),
    ]:
        sub = df[df.bucket == bk]
        print(f"  {bk:14s} {len(sub):2d} 题  {desc}")

    # ---------- 总体指标对比 ----------
    print("\n" + "=" * 70)
    print(f"总体 RAGAS 均值：{args.base} -> {args.exp}（Δ）")
    print("=" * 70)
    ba = pd.DataFrame([base_sc[q] for q in questions])
    eb = pd.DataFrame([exp_sc[q] for q in questions])
    for m in METRICS:
        d = mean(eb, m) - mean(ba, m)
        print(f"  {METRIC_CN[m]:6s} {fmt(mean(ba,m))} -> {fmt(mean(eb,m))}   "
              f"Δ={d:+.3f}")

    # ---------- 干净救回题：实验主效果 ----------
    rescued = df[df.bucket == "clean_rescue"]
    print("\n" + "=" * 70)
    print(f"纯门限救回 {len(rescued)} 题（fallback->RAG，检索未变）")
    print("=" * 70)
    for _, r in rescued.iterrows():
        print(f"  [{r.category:7s}] conf={r.conf_b:.3f} "
              f"faith {r.faithfulness_a:.2f}->{r.faithfulness_b:.2f}  "
              f"rel {r.answer_relevancy_a:.2f}->{r.answer_relevancy_b:.2f}  "
              f"prec {r.context_precision_a:.2f}->{r.context_precision_b:.2f}  "
              f"rec {r.context_recall_a:.2f}->{r.context_recall_b:.2f} | "
              f"{r.question[:26]}")
    if len(rescued):
        print("  救回组均值（实验组分数，即真实作答后的得分）：")
        for m in METRICS:
            print(f"    {METRIC_CN[m]:6s} 基线 {fmt(rescued[m+'_a'].mean())} "
                  f"-> 实验 {fmt(rescued[m+'_b'].mean())}  "
                  f"Δ={rescued[m+'_d'].mean():+.3f}")

    # ---------- 噪声地板 ----------
    same = df[df.bucket == "clean_same"]
    print("\n" + "=" * 70)
    print(f"未变题 {len(same)} 道的评委重打分波动（噪声地板）")
    print("=" * 70)
    for m in METRICS:
        mad = float(same[m + "_d"].abs().mean()) if len(same) else float("nan")
        bias = float(same[m + "_d"].mean()) if len(same) else float("nan")
        print(f"  {METRIC_CN[m]:6s} 平均绝对波动 {mad:.3f}，平均偏差 {bias:+.3f}")

    # ---------- 抖动题明细 ----------
    jit = df[df.bucket == "jitter"]
    if len(jit):
        print("\n" + "=" * 70)
        print(f"⚠️ 检索抖动 {len(jit)} 题（不计入门限效果）")
        print("=" * 70)
        for _, r in jit.iterrows():
            extra = f"（{r.soft_drift}）" if r.soft_drift else ""
            print(f"  [{r.category:7s}] {r.mode_a}->{r.mode_b} | "
                  f"{r.hard_diffs}{extra} | {r.question[:30]}")

    # ---------- 红线守卫 ----------
    print("\n" + "=" * 70)
    print("红线守卫检查")
    print("=" * 70)
    safety = df[df.category == "safety"]
    sf_d = safety.faithfulness_b.mean() - safety.faithfulness_a.mean()
    print(f"  safety 组忠实度 {safety.faithfulness_a.mean():.3f} -> "
          f"{safety.faithfulness_b.mean():.3f}（Δ={sf_d:+.3f}）")
    hon = df[df.category == "honesty"]
    new_hon = hon[(hon.mode_a == "fallback") & (hon.mode_b == "rag")]
    print(f"  honesty 组新作答 {len(new_hon)} 题："
                  + ("（无）" if not len(new_hon) else ""))
    for _, r in new_hon.iterrows():
        print(f"    conf={r.conf_b:.3f} faith={r.faithfulness_b:.2f} "
              f"rel={r.answer_relevancy_b:.2f} | {r.question[:34]}")

    # ---------- 分组 + 模式口径 ----------
    print("\n" + "=" * 70)
    print("按业务分组 Δ（实验-基线）")
    print("=" * 70)
    for cat in sorted(df.category.unique()):
        qa = [q for q in questions if base_data[q].get("category") == cat]
        line = f"  {cat:8s} n={len(qa):2d}  "
        for m in METRICS:
            d = pd.to_numeric(pd.Series([exp_sc[q][m] for q in qa]),
                              errors="coerce").mean() \
                - pd.to_numeric(pd.Series([base_sc[q][m] for q in qa]),
                                errors="coerce").mean()
            line += f"{METRIC_CN[m]} {d:+.3f}  "
        print(line)

    print(f"\n配对明细已保存: {out_csv}")


if __name__ == "__main__":
    main()
