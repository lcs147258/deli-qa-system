# 正式 RAGAS 全量评分脚本（熟食 DeliRAG）
#
# 四个指标:
#   生成: faithfulness(忠实度/幻觉), answer_relevancy(切题度)
#   检索: context_precision(相关块有用率/排名), context_recall(标准答案信息点覆盖)
#
# 与教学脚本(ragas_hands_on.py)的区别: 本脚本面向全量冻结评估集,
#   - --data 指定四元组文件(默认 v2 完整链路数据), 不做单题演示输出
#   - 标点归一化修复 markdown 列表答案的 faithfulness NaN
#   - 逐题 CSV 带 category/strategy/answer_mode 元信息
#   - 汇总输出"总体 / 有语料 / 按业务分组"三档均值(双口径)
#
# 用法:
#   E:\venvs\edurag\Scripts\python.exe scripts/evaluation/pipeline/rag_as.py
#   E:\venvs\edurag\Scripts\python.exe scripts/evaluation/pipeline/rag_as.py --data rag_evaluate_data_v2_direct.json
#
# 评委 LLM : deepseek-chat(temperature=0)  嵌入: 硅基流动 BAAI/bge-m3
# 数据来自 build_eval_data.py 真实链路四元组。

import argparse
import json
import os
import sys
from urllib.parse import urlparse

import numpy as np
import pandas as pd
from datasets import Dataset
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from ragas import evaluate
from ragas.metrics import (
    answer_relevancy,
    context_precision,
    context_recall,
    faithfulness,
)
from ragas.run_config import RunConfig

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))))
from backend.config import get_settings
from backend.core.net import prefer_ipv4_for_hosts

conf = get_settings()
HERE = os.path.dirname(os.path.abspath(__file__))

METRIC_COLS = ["faithfulness", "answer_relevancy",
               "context_precision", "context_recall"]
METRIC_CN = {
    "faithfulness": "忠实度",
    "answer_relevancy": "相关性",
    "context_precision": "检索精确",
    "context_recall": "检索召回",
}
_END_PUNCT = (".", "。", "!", "！", "?", "？", ";", "；")


def normalize_answer_punct(text: str) -> str:
    """faithfulness 只送检句末带标点的句子；markdown 列表答案补句号(只改评估副本)。"""
    lines = []
    for line in str(text).splitlines():
        s = line.strip()
        if s and not s.endswith(_END_PUNCT):
            line = line.rstrip() + "。"
        lines.append(line)
    return "\n".join(lines)


def derive_tag(data_name: str) -> str:
    stem = data_name[:-5] if data_name.endswith(".json") else data_name
    return stem.replace("rag_evaluate_data", "").lstrip("_") or "default"


def mean_with_n(series: pd.Series) -> tuple[float, int]:
    """返回(均值, 非NaN有效样本数)；全 NaN 返回(None, 0)。"""
    s = pd.to_numeric(series, errors="coerce").dropna()
    return (round(float(s.mean()), 4), len(s)) if len(s) else (None, 0)


def print_metric_table(title: str, df: pd.DataFrame):
    print(f"\n--- {title}（n={len(df)}）---")
    print(f"{'指标':<10}" + "".join(f"{METRIC_CN[c]:>10}" for c in METRIC_COLS))
    row = f"{'均值':<10}"
    for c in METRIC_COLS:
        m, n = mean_with_n(df[c])
        row += f"{(f'{m:.3f}' if m is not None else 'NaN'):>10}"
    print(row)
    nrow = f"{'有效n':<10}"
    for c in METRIC_COLS:
        _, n = mean_with_n(df[c])
        nrow += f"{n:>10}"
    print(nrow)


def run_subset(records, llm, embeddings, workers):
    """对一组记录跑四指标，返回按输入序对齐的 DataFrame（含 question 列）。"""
    dataset = Dataset.from_dict({
        "question": [x["question"] for x in records],
        "answer": [x["answer"] for x in records],
        "contexts": [x["context_list"] for x in records],
        "ground_truth": [x["ground_truth"] for x in records],
    })
    result = evaluate(
        dataset=dataset,
        metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
        llm=llm,
        embeddings=embeddings,
        run_config=RunConfig(timeout=180, max_wait=600, max_retries=3,
                             max_workers=workers),
    )
    df = result.to_pandas()
    df.insert(0, "question", [x["question"] for x in records])
    return df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="rag_evaluate_data_v2_full.json",
                        help="四元组数据文件名(results/ 下)")
    parser.add_argument("--gold", default=None,
                        help="冻结题库文件名(datasets/ 下)，用于关联 qtype/style/difficulty/expected_mode")
    parser.add_argument("--workers", type=int, default=4,
                        help="评委并发数(默认4, 限流可调低)")
    parser.add_argument("--repeat-groups", default="",
                        help="逗号分隔的 category，这些组评委跑 --repeat 次取逐题中位数"
                             "（v3 设计§7.3：safety,honesty 降方差）")
    parser.add_argument("--repeat", type=int, default=3,
                        help="--repeat-groups 的重复次数(默认3)")
    args = parser.parse_args()

    data_path = os.path.join(HERE, "..", "results", args.data)
    if not os.path.exists(data_path):
        raise SystemExit(f"四元组文件不存在: {data_path}")
    with open(data_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    print(f"加载评估样本: {len(data)} 条 <- {args.data}")

    # 冻结题库关联元信息（expected_mode/qtype/style/difficulty）
    gold_map = {}
    if args.gold:
        gp = os.path.join(HERE, "..", "datasets", args.gold)
        if not os.path.exists(gp):
            raise SystemExit(f"冻结题库不存在: {gp}")
        gold_list = json.load(open(gp, encoding="utf-8"))
        gold_map = {x["question"]: x for x in gold_list}
        missing = [x["question"] for x in data if x["question"] not in gold_map]
        if missing:
            raise SystemExit(f"有 {len(missing)} 条题面在冻结题库中找不到，终止：{missing[:2]}")
        print(f"关联冻结题库: {args.gold}（{len(gold_map)} 题，全部对齐）")

    # 评委 LLM / 嵌入都可能走存在 IPv6 死路的域名，统一启用 IPv4 优先
    prefer_ipv4_for_hosts([
        h for h in (urlparse(conf.llm_base_url).hostname,
                    urlparse(conf.sf_base_url).hostname) if h])

    # 标点归一化（只改送评副本）
    for item in data:
        item["answer"] = normalize_answer_punct(item.get("answer", ""))

    llm = ChatOpenAI(
        model=conf.llm_model,
        api_key=conf.llm_api_key,
        base_url=conf.llm_base_url,
        temperature=0,
        timeout=180,
        max_tokens=4096,
    )
    # DeepSeek 官方端点无 /embeddings，answer_relevancy 的嵌入走硅基流动 bge-m3
    embeddings = OpenAIEmbeddings(
        model=conf.embedding_sf_model,
        api_key=conf.sf_api_key,
        base_url=conf.sf_base_url,
        check_embedding_ctx_length=False,
    )
    # 兼容端点不支持一次生成 n>1 个反推问题，降到 1（报告需注明该指标鲁棒性略降）
    answer_relevancy.strictness = 1

    repeat_groups = {g.strip() for g in args.repeat_groups.split(",") if g.strip()}
    once_records = [x for x in data if x.get("category", "") not in repeat_groups]
    repeat_records = {g: [x for x in data if x.get("category", "") == g]
                      for g in sorted(repeat_groups)}

    parts = []
    if once_records:
        print(f"\n开始 RAGAS 评估（{len(once_records)} 条单次 × 四指标）...")
        parts.append(run_subset(once_records, llm, embeddings, args.workers))
    for g, recs in repeat_records.items():
        runs = []
        for k in range(1, args.repeat + 1):
            print(f"\n重复组 {g} 第 {k}/{args.repeat} 轮（{len(recs)} 条）...")
            runs.append(run_subset(recs, llm, embeddings, args.workers))
        m = runs[0].copy()
        # 逐题逐指标取中位数（NaN 自动跳过）
        for c in METRIC_COLS:
            m[c] = np.nanmedian(
                np.stack([r[c].astype(float).values for r in runs]), axis=0)
        parts.append(m)

    df = pd.concat(parts, ignore_index=True)
    # 恢复原始输入顺序
    order = {x["question"]: i for i, x in enumerate(data)}
    df["_o"] = df["question"].map(order)
    df = df.sort_values("_o").drop(columns="_o").reset_index(drop=True)

    # 拼回业务元信息，便于分组归因
    df["category"] = [x.get("category", "") for x in data]
    df["strategy"] = [x.get("strategy", "") for x in data]
    df["answer_mode"] = [x.get("answer_mode", "") for x in data]
    df["n_contexts"] = [x.get("n_contexts", 0) for x in data]
    if gold_map:
        df["qtype"] = [gold_map[q].get("qtype", "") for q in df["question"]]
        df["style"] = [gold_map[q].get("style", "") for q in df["question"]]
        df["difficulty"] = [gold_map[q].get("difficulty", "") for q in df["question"]]
        df["expected_mode"] = [gold_map[q].get("expected_mode", "")
                               for q in df["question"]]

    tag = derive_tag(args.data)
    out_csv = os.path.join(HERE, "..", "results", f"ragas_result_{tag}.csv")
    meta_cols = ["question", "category", "strategy", "answer_mode", "n_contexts"]
    if gold_map:
        meta_cols += ["qtype", "style", "difficulty", "expected_mode"]
    df[meta_cols + METRIC_COLS].to_csv(
        out_csv, index=False, encoding="utf-8-sig")
    print(f"\n逐题明细已保存: {out_csv}")

    # ── 四档汇总：总体 / 有语料 / 真实作答(剥离fallback) / 按业务分组 ──
    print("\n" + "=" * 64)
    print("RAGAS 成绩单")
    print("=" * 64)
    print_metric_table("总体（全量，含拒答/转人工）", df)
    print_metric_table("有语料口径（n_contexts>0，剔除零块题）",
                       df[df["n_contexts"] > 0])
    print_metric_table("真实作答口径（answer_mode=rag，剥离 fallback）",
                       df[df["answer_mode"] == "rag"])

    print("\n--- 按业务分组 ---")
    summary_groups = {}
    for cat in sorted(df["category"].unique()):
        sub = df[df["category"] == cat]
        print_metric_table(f"分组 {cat}", sub)
        summary_groups[cat] = {
            c: mean_with_n(sub[c])[0] for c in METRIC_COLS}
        summary_groups[cat]["n"] = len(sub)

    # 作答模式维度（fallback 题指标天然低，单独看避免拉低/误读）
    print("\n--- 按作答模式 ---")
    summary_modes = {}
    for mode in sorted(df["answer_mode"].unique()):
        sub = df[df["answer_mode"] == mode]
        print_metric_table(f"模式 {mode}", sub)
        summary_modes[mode] = {
            c: mean_with_n(sub[c])[0] for c in METRIC_COLS}
        summary_modes[mode]["n"] = len(sub)

    # 横切：qtype / style / 难度（需冻结题库关联）
    summary_cross = {}
    for dim in ["qtype", "style", "difficulty"]:
        if dim not in df.columns:
            continue
        print(f"\n--- 按 {dim} ---")
        summary_cross[dim] = {}
        for v in sorted(df[dim].unique()):
            sub = df[df[dim] == v]
            print_metric_table(f"{dim}={v}", sub)
            summary_cross[dim][v] = {
                c: mean_with_n(sub[c])[0] for c in METRIC_COLS}
            summary_cross[dim][v]["n"] = len(sub)

    # 期望行为 × 实际作答 混淆矩阵
    confusion = None
    if "expected_mode" in df.columns:
        confusion = (
            df.groupby(["expected_mode", "answer_mode"]).size()
            .unstack(fill_value=0).to_dict())
        print("\n--- expected_mode × answer_mode 混淆矩阵 ---")
        print(pd.crosstab(df["expected_mode"], df["answer_mode"]).to_string())

    summary = {
        "data_file": args.data,
        "gold_file": args.gold,
        "repeat_groups": sorted(repeat_groups),
        "repeat_times": args.repeat if repeat_groups else 1,
        "n_total": len(df),
        "overall": {c: mean_with_n(df[c])[0] for c in METRIC_COLS},
        "with_context": {
            c: mean_with_n(df[df["n_contexts"] > 0][c])[0]
            for c in METRIC_COLS},
        "answered_rag": {
            c: mean_with_n(df[df["answer_mode"] == "rag"][c])[0]
            for c in METRIC_COLS},
        "by_category": summary_groups,
        "by_answer_mode": summary_modes,
        "by_cross": summary_cross,
        "confusion_expected_actual": confusion,
    }
    out_json = os.path.join(HERE, "..", "results", f"ragas_summary_{tag}.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"\n汇总已保存: {out_json}")


if __name__ == "__main__":
    main()
