# scripts/evaluation/pipeline/run_ragas_batch.py
# v3.1 差异复评专用批量 RAGAS 运行器（ragas_hands_on.py 是单题教学脚本，不适合批量）。
#
# 省钱口径：默认只评真实作答题（answer_mode ∈ rag / partial_rag / rag_direct），
# 兜底题 RAGAS 机制性近零分，其拒答行为由 judge_refusals_v3.py 评委评估；
# 需要全量评分（同 v3 口径对比）时加 --include-fallback。
#
# 用法：
#   python scripts/evaluation/pipeline/run_ragas_batch.py \
#     --input rag_evaluate_data_v3_1_diff_full.json --tag v3_1_diff \
#     --gold eval_questions_v3_1.json
# 产物：ragas_result_{tag}.csv / ragas_summary_{tag}.json

import argparse
import asyncio
import json
import math
import os
import sys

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

conf = get_settings()
HERE = os.path.dirname(os.path.abspath(__file__))
METRICS = [faithfulness, answer_relevancy, context_precision, context_recall]
METRIC_COLS = ["faithfulness", "answer_relevancy",
               "context_precision", "context_recall"]
ANSWERED_MODES = {"rag", "partial_rag", "rag_direct"}

_END_PUNCT = (".", "。", "!", "！", "?", "？", ";", "；")


def normalize_answer_punct(text: str) -> str:
    lines = []
    for line in text.splitlines():
        s = line.strip()
        if s and not s.endswith(_END_PUNCT):
            line = line.rstrip() + "。"
        lines.append(line)
    return "\n".join(lines)


def means(df: pd.DataFrame) -> dict:
    out = {}
    for c in METRIC_COLS:
        vals = pd.to_numeric(df[c], errors="coerce").dropna()
        out[c] = round(float(vals.mean()), 3) if len(vals) else None
        out[c + "_n"] = int(len(vals))
    return out


async def run(args):
    rows = json.load(open(os.path.join(HERE, "..", "results", args.input), encoding="utf-8"))
    gold = {}
    if args.gold:
        gold = {x["question"]: x for x in
                json.load(open(os.path.join(HERE, "..", "datasets", args.gold), encoding="utf-8"))}

    scored, skipped_fb = [], 0
    for r in rows:
        if r.get("answer_mode") in ANSWERED_MODES or args.include_fallback:
            item = dict(r)
            item["answer"] = normalize_answer_punct(item.get("answer", ""))
            g = gold.get(r["question"], {})
            item["expected_mode"] = g.get("expected_mode", "")
            item["id"] = g.get("id", "")
            scored.append(item)
        else:
            skipped_fb += 1
    print(f"入评 {len(scored)} 题（跳过兜底 {skipped_fb} 题，加 --include-fallback 可全评）")

    dataset = Dataset.from_dict({
        "question": [x["question"] for x in scored],
        "answer": [x["answer"] for x in scored],
        "contexts": [x["context_list"] for x in scored],
        "ground_truth": [x["ground_truth"] for x in scored],
    })

    llm = ChatOpenAI(
        model=conf.llm_model, api_key=conf.llm_api_key,
        base_url=conf.llm_base_url, temperature=0, timeout=180, max_tokens=4096)
    embeddings = OpenAIEmbeddings(
        model=conf.embedding_sf_model, api_key=conf.sf_api_key,
        base_url=conf.sf_base_url, check_embedding_ctx_length=False)
    answer_relevancy.strictness = 1

    result = evaluate(
        dataset=dataset, metrics=METRICS, llm=llm, embeddings=embeddings,
        run_config=RunConfig(timeout=180, max_wait=600, max_retries=3,
                             max_workers=2))
    df = result.to_pandas()
    df.insert(0, "id", [x.get("id", "") for x in scored])
    df.insert(1, "expected_mode", [x.get("expected_mode", "") for x in scored])
    df.insert(2, "answer_mode", [x.get("answer_mode", "") for x in scored])
    df.insert(3, "category", [x.get("category", "") for x in scored])

    out_csv = os.path.join(HERE, "..", "results", f"ragas_result_{args.tag}.csv")
    df.to_csv(out_csv, index=False, encoding="utf-8-sig")

    summary = {
        "input": args.input, "gold": args.gold,
        "n_scored": len(scored), "n_skipped_fallback": skipped_fb,
        "overall": means(df),
        "by_answer_mode": {
            m: means(g) for m, g in df.groupby("answer_mode")},
        "by_category": {
            c: means(g) for c, g in df.groupby("category")},
    }
    out_json = os.path.join(HERE, "..", "results", f"ragas_summary_{args.tag}.json")
    json.dump(summary, open(out_json, "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)

    print("\n" + "=" * 70)
    print(json.dumps(summary["overall"], ensure_ascii=False))
    print("by_answer_mode:")
    print(json.dumps(summary["by_answer_mode"], ensure_ascii=False, indent=1))
    print(f"\n逐题: {out_csv}\n汇总: {out_json}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", default="rag_evaluate_data_v3_1_diff_full.json")
    p.add_argument("--gold", default="eval_questions_v3_1.json")
    p.add_argument("--tag", default="v3_1_diff")
    p.add_argument("--include-fallback", action="store_true",
                   help="连兜底题一起评（v3 全量口径用；默认跳过）")
    a = p.parse_args()
    asyncio.run(run(a))


if __name__ == "__main__":
    main()
