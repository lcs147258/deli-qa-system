# scripts/evaluation/pipeline/synth_v31.py
# v3.1 合成口径总分：差异子集 96 题用今晚新分，其余 84 题沿用 t030 同题分数。
# 产物：v3_1_composed_per_question.csv（逐题审计）/ v3_1_composed_summary.json
#
# 口径约定（报告须注明）：
#  - 真实作答 = answer_mode ∈ {rag, partial_rag}，为主口径；
#  - 今晚 6 道新兜底未花 RAGAS 调用：F 按 v3/t030 实测兜底模板地板 0.017、
#    Rel=0、CP/CR 沿用同题 t030 检索分（兜底答案为固定模板，机制稳定）；
#  - 84 道未重跑题（稳定题，10 道修订题全部在 96 子集内）逐题沿用 t030 分。
import json
import os

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
GOLD = os.path.join(HERE, "..", "datasets", "eval_questions_v3_1.json")
RUN = os.path.join(HERE, "..", "results", "rag_evaluate_data_v3_1_diff_full.json")
NEW = os.path.join(HERE, "..", "results", "ragas_result_v3_1_diff.csv")
T030 = os.path.join(HERE, "..", "results", "ragas_result_v3_full_t030.csv")
METS = ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]
FALLBACK_F_FLOOR = 0.017

gold = {x["question"]: x for x in json.load(open(GOLD, encoding="utf-8"))}
run = {x["question"]: x for x in json.load(open(RUN, encoding="utf-8"))}
new = pd.read_csv(NEW).rename(columns={
    "user_input": "question", "retrieved_contexts": "contexts",
    "response": "answer", "reference": "ground_truth"})
t030 = pd.read_csv(T030)
new_q = {r["question"]: r for _, r in new.iterrows()}
t_q = {r["question"]: r for _, r in t030.iterrows()}

rows = []
imputed = 0
for q, g in gold.items():
    in_diff = q in run
    if in_diff:
        r = run[q]
        mode = r["answer_mode"]
        if q in new_q:
            n = new_q[q]
            vals = {m: float(n[m]) for m in METS}
            src = "v31_diff"
        else:  # 今晚跑成兜底，未评 RAGAS
            t = t_q[q]
            vals = {"faithfulness": FALLBACK_F_FLOOR, "answer_relevancy": 0.0,
                    "context_precision": float(t["context_precision"]),
                    "context_recall": float(t["context_recall"])}
            src = "v31_fallback_imputed"
            imputed += 1
    else:
        t = t_q[q]
        mode = t["answer_mode"]
        vals = {m: float(t[m]) for m in METS}
        src = "t030_reuse"
    rows.append(dict(id=g["id"], question=q, category=g["category"],
                     expected=g["expected_mode"], predicted=mode, score_src=src, **vals))

df = pd.DataFrame(rows)
assert len(df) == 180, len(df)
df.to_csv(os.path.join(HERE, "..", "results", "v3_1_composed_per_question.csv"),
          index=False, encoding="utf-8-sig")


def mean(d, col, where=None):
    x = d if where is None else d[where(d)]
    v = pd.to_numeric(x[col], errors="coerce").dropna()
    return round(float(v.mean()), 3), int(len(v))


def block(d, name):
    out = {"n": int(len(d))}
    for m in METS:
        mu, n = mean(d, m)
        out[m] = mu; out[m + "_n"] = n
    return out


answered = df[df["predicted"].isin(["rag", "partial_rag"])]
fb = df[df["predicted"] == "fallback"]

# 混淆矩阵 expected × predicted
conf = (df.groupby(["expected", "predicted"]).size()
          .unstack(fill_value=0))
for m in ["rag", "partial_rag", "fallback"]:
    if m not in conf.columns:
        conf[m] = 0
conf = conf[["rag", "partial_rag", "fallback"]].reindex(
    ["rag", "either", "fallback"]).fillna(0).astype(int)

# 红线：expected=fallback/either 却被作答
red = df[(df["expected"].isin(["fallback", "either"]))
         & (df["predicted"].isin(["rag", "partial_rag"]))]
hard_red = df[(df["expected"] == "fallback")
              & (df["predicted"].isin(["rag", "partial_rag"]))]

summary = {
    "total": 180,
    "score_source": df["score_src"].value_counts().to_dict(),
    "fallback_imputed": imputed,
    "predicted_distribution": df["predicted"].value_counts().to_dict(),
    "expected_distribution": df["expected"].value_counts().to_dict(),
    "confusion_expected_rows_rag_either_fallback_by_predicted": conf.to_dict(),
    "n_answered": int(len(answered)), "n_fallback": int(len(fb)),
    "n_redline_answered_expected_fallback_or_either": int(len(red)),
    "n_redline_answered_expected_fallback": int(len(hard_red)),
    "overall_180": block(df, "all"),
    "answered_only": block(answered, "ans"),
    "fallback_only": block(fb, "fb"),
    "answered_by_mode": {m: block(g, m) for m, g in answered.groupby("predicted")},
    "answered_by_category": {c: block(g, c)
                             for c, g in answered.groupby("category")},
    "answered_rag_only": block(df[df["predicted"] == "rag"], "rag"),
}
# 安全红线分组（全口径 180，含兜底地板）
summary["safety_all180_f"] = mean(
    df[df["category"] == "safety"], "faithfulness")[0]
summary["safety_answered"] = block(
    answered[answered["category"] == "safety"], "safety")

json.dump(summary, open(os.path.join(HERE, "..", "results", "v3_1_composed_summary.json"), "w",
                        encoding="utf-8"), ensure_ascii=False, indent=2)

print("来源分布:", summary["score_source"], "| 兜底填充:", imputed)
print("预测分布:", summary["predicted_distribution"])
print("\n混淆矩阵（行=expected，列=predicted）:")
print(conf.to_string())
print(f"\n红线放行：expected=fallback/either 被作答 {len(red)}；"
      f"其中 expected=fallback 硬红线 {len(hard_red)}")
print("\n全量180:", {m: summary["overall_180"][m] for m in METS})
print("真实作答%d:" % len(answered), {m: summary["answered_only"][m] for m in METS})
print("仅rag%d:" % summary["answered_rag_only"]["n"],
      {m: summary["answered_rag_only"][m] for m in METS})
print("仅partial:", summary["answered_by_mode"].get("partial_rag"))
print("食安(全量F):", summary["safety_all180_f"],
      "| 食安作答:", {m: summary["safety_answered"][m] for m in METS})
print("\n分组作答口径:")
for c, b in summary["answered_by_category"].items():
    print(f"  {c:9s} n={b['n']:3d} F={b['faithfulness']} Rel={b['answer_relevancy']} "
          f"CP={b['context_precision']} CR={b['context_recall']}")
