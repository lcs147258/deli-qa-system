# RAGAS 四指标教学脚本（熟食 DeliRAG）
#
# 用法:
#   单条冒烟（默认第 1 题，index=0 猪头肉）:
#     E:\venvs\edurag\Scripts\python.exe scripts/evaluation/pipeline/ragas_hands_on.py
#   指定题号（0 起，逗号分隔，可跑多条对比）:
#     E:\venvs\edurag\Scripts\python.exe scripts/evaluation/pipeline/ragas_hands_on.py --indices 0,4,11
#
# 裁判 LLM : deepseek-chat（非推理模型，陈述抽取稳定，temperature=0）
# 嵌入模型 : 硅基流动 BAAI/bge-m3（DeepSeek 官方端点无 /embeddings，必须另接）
# 打分对象 : rag_evaluate_data.json 里已有的真实链路四元组（无需起 Milvus）

import argparse
import asyncio
import json
import os
import sys

from datasets import Dataset
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from ragas import evaluate
from ragas.metrics import (
    answer_relevancy,
    context_precision,
    context_recall,
    faithfulness,
)
from ragas.metrics.base import get_segmenter
from ragas.run_config import RunConfig

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
from backend.config import get_settings

conf = get_settings()
HERE = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.path.join(HERE, "..", "results", "rag_evaluate_data.json")

METRICS = [faithfulness, answer_relevancy, context_precision, context_recall]

# RAGAS faithfulness 只收以 . 。 ! ！ 结尾的句子；markdown 列表答案往往没有句末
# 标点，会被滤成 0 句导致 NaN。打分前对“答案副本”补句号（不改生产答案/原始数据）。
_END_PUNCT = (".", "。", "!", "！", "?", "？", ";", "；")


def normalize_answer_punct(text: str) -> str:
    lines = []
    for line in text.splitlines():
        s = line.strip()
        if s and not s.endswith(_END_PUNCT):
            line = line.rstrip() + "。"
        lines.append(line)
    return "\n".join(lines)


def show_segmentation(raw: str, fixed: str):
    """现场展示 RAGAS 的句子切分与“句末标点过滤”前后差异。"""
    segmenter = get_segmenter(language="english", clean=False)
    raw_sents = [s for s in segmenter.segment(raw) if s.strip()]
    kept_raw = [s for s in raw_sents if s.strip().endswith((".", "。", "!", "！"))]
    fixed_sents = [s for s in segmenter.segment(fixed) if s.strip()]
    print("-" * 80)
    print("【faithfulness 预处理现场】RAGAS 只把句末带句号的句子送去抽陈述：")
    print(f"  原答案切出 {len(raw_sents)} 句，带句末标点的只有 {len(kept_raw)} 句"
          f" -> {'NaN 警告' if not kept_raw else '正常'}")
    print(f"  补句号后切出 {len(fixed_sents)} 句，全部送检")
    print("-" * 80)


def build_dataset(indices, fix_punct: bool):
    with open(DATA_FILE, "r", encoding="utf-8") as f:
        all_data = json.load(f)
    picked = []
    for i in indices:
        item = dict(all_data[i])
        if fix_punct:
            item["answer"] = normalize_answer_punct(item["answer"])
        picked.append(item)
    return Dataset.from_dict({
        "question": [x["question"] for x in picked],
        "answer": [x["answer"] for x in picked],
        "contexts": [x["context_list"] for x in picked],
        "ground_truth": [x["ground_truth"] for x in picked],
    }), picked


async def _faith_worksheet(llm, sample):
    """直接调 faithfulness 内部两步：抽陈述 -> 逐条 NLI 裁决，把评委草稿打出来。"""
    from ragas.llms import LangchainLLMWrapper
    faithfulness.llm = LangchainLLMWrapper(llm)
    row = {
        "user_input": sample["question"],
        "response": sample["answer"],
        "retrieved_contexts": sample["context_list"],
    }
    ss = await faithfulness._create_statements(row, callbacks=None)
    statements = []
    for c in ss.sentences:
        statements.extend(c.simpler_statements)
    verdicts = await faithfulness._create_verdicts(row, statements, callbacks=None)

    print("=" * 80)
    print("【评委阅卷草稿】faithfulness 两步走的完整中间产物（第 1 个样本）")
    print("=" * 80)
    print("第 1 步 答案拆出的原子陈述：")
    for i, s in enumerate(statements, 1):
        print(f"  S{i}: {s}")
    print("\n第 2 步 逐条对照上下文裁决：")
    supported = 0
    for i, v in enumerate(verdicts.statements, 1):
        flag = "✅有据" if v.verdict == 1 else "❌无据"
        if v.verdict == 1:
            supported += 1
        print(f"  S{i} {flag} | {v.statement}")
        print(f"       理由: {v.reason}")
    total = len(verdicts.statements)
    print(f"\n  => {supported}/{total} = {supported / total:.3f}" if total else "  => 无陈述")
    print("=" * 80)


def show_judge_prompts(llm, embeddings):
    """揭秘：把 RAGAS 实际发给评委 LLM 的评分指令打印出来看看。"""
    print("=" * 80)
    print("【揭秘】RAGAS 给评委 LLM 的评分指令长这样（以 faithfulness 为例）：")
    print("=" * 80)
    try:
        prompts = faithfulness.get_prompts()
        for key, p in prompts.items():
            text = getattr(p, "instruction", None) or str(p)
            print(f"--- {key} ---")
            print(text[:900])
            print()
    except Exception as e:
        print(f"（当前 ragas 版本未暴露 prompt 内省接口，跳过：{e}）")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--indices", default="0",
                        help="四元组数据题号，0 起，逗号分隔，如 0,4,11")
    parser.add_argument("--no-fix", action="store_true",
                        help="关闭答案标点归一化（用于对比 NaN 现象）")
    parser.add_argument("--verdicts", action="store_true",
                        help="打印 faithfulness 的陈述抽取与逐条裁决草稿")
    args = parser.parse_args()
    indices = [int(x) for x in args.indices.split(",")]
    fix_punct = not args.no_fix

    # 拿原始答案做切分对比演示
    with open(DATA_FILE, "r", encoding="utf-8") as f:
        raw_answer = json.load(f)[indices[0]]["answer"]
    show_segmentation(raw_answer, normalize_answer_punct(raw_answer))

    dataset, picked = build_dataset(indices, fix_punct)

    # 评委 LLM：temperature=0 要稳定；max_tokens 给足防陈述抽取被截断（N/A）
    llm = ChatOpenAI(
        model=conf.llm_model,
        api_key=conf.llm_api_key,
        base_url=conf.llm_base_url,
        temperature=0,
        timeout=180,
        max_tokens=4096,
    )
    # answer_relevancy 需要的 embedding 走硅基流动
    embeddings = OpenAIEmbeddings(
        model=conf.embedding_sf_model,
        api_key=conf.sf_api_key,
        base_url=conf.sf_base_url,
        check_embedding_ctx_length=False,
    )
    # 兼容端点不支持一次生成 n>1 个反推问题，降到 1
    answer_relevancy.strictness = 1

    show_judge_prompts(llm, embeddings)

    if args.verdicts:
        asyncio.run(_faith_worksheet(llm, picked[0]))

    print("=" * 80)
    print(f"【打分开始】{len(indices)} 条样本，每条约十几次评委调用，请耐心等 1-3 分钟")
    print("=" * 80)
    result = evaluate(
        dataset=dataset,
        metrics=METRICS,
        llm=llm,
        embeddings=embeddings,
        run_config=RunConfig(timeout=180, max_wait=600, max_retries=3,
                             max_workers=2),
    )

    df = result.to_pandas()
    df.insert(0, "idx", indices)

    print("\n" + "=" * 80)
    print("【打分结果】")
    print("=" * 80)
    for i, (idx, row) in enumerate(zip(indices, df.itertuples())):
        print(f"\n第 {idx + 1} 题：{picked[i]['question']}")
        print(f"  检回块数: {len(picked[i]['context_list'])}")
        print(f"  faithfulness       = {row.faithfulness:.3f}   <- 答案几句话有上下文依据")
        print(f"  answer_relevancy   = {row.answer_relevancy:.3f}   <- 答案切不切题")
        print(f"  context_precision  = {row.context_precision:.3f}   <- 检回的块有用率/排名")
        print(f"  context_recall     = {row.context_recall:.3f}   <- 标准答案信息点覆盖率")

    out_csv = os.path.join(HERE, "..", "results", "ragas_hands_on_result.csv")
    df.to_csv(out_csv, index=False, encoding="utf-8-sig")
    print(f"\n逐题明细已保存: {out_csv}")


if __name__ == "__main__":
    import pandas as pd  # noqa: E402
    main()
