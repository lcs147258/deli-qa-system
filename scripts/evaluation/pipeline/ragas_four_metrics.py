# RAGAS 四指标分步拆解脚本（熟食 DeliRAG 教学用）
#
# 这个脚本不调用黑盒 evaluate()，而是把每个指标单独拎出来跑，
# 并打印评委 LLM 的完整中间产物（抽了哪些陈述/反推了什么问题/逐块判定/GT归因）。
#
# 用法（四条命令，每个指标自己跑一遍）:
#   E:\venvs\edurag\Scripts\python.exe scripts/evaluation/pipeline/ragas_four_metrics.py --metric faith
#   E:\venvs\edurag\Scripts\python.exe scripts/evaluation/pipeline/ragas_four_metrics.py --metric relev
#   E:\venvs\edurag\Scripts\python.exe scripts/evaluation/pipeline/ragas_four_metrics.py --metric precision
#   E:\venvs\edurag\Scripts\python.exe scripts/evaluation/pipeline/ragas_four_metrics.py --metric recall
#   一次全跑: --metric all
#   换题:     --idx 4   （0 起；4=牛腱检索事故题，11=品牌拒答题）
#
# 评委 deepseek-chat + 硅基流动 bge-m3，数据读 rag_evaluate_data.json，无需起库。

import argparse
import asyncio
import json
import os
import sys

import numpy as np
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from ragas.dataset_schema import SingleTurnSample
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import (
    answer_relevancy,
    context_precision,
    context_recall,
    faithfulness,
)
from ragas.metrics._answer_relevance import ResponseRelevanceInput
from ragas.metrics._context_precision import QAC as CP_QAC
from ragas.metrics._context_recall import QCA as CR_QCA

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
from backend.config import get_settings

conf = get_settings()
HERE = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.path.join(HERE, "..", "results", "rag_evaluate_data.json")

_END_PUNCT = (".", "。", "!", "！", "?", "？", ";", "；")


def normalize_answer_punct(text: str) -> str:
    lines = []
    for line in text.splitlines():
        s = line.strip()
        if s and not s.endswith(_END_PUNCT):
            line = line.rstrip() + "。"
        lines.append(line)
    return "\n".join(lines)


def banner(title):
    print("\n" + "#" * 82)
    print(f"# {title}")
    print("#" * 82)


def load_sample(idx: int):
    data = json.load(open(DATA_FILE, encoding="utf-8"))
    item = data[idx]
    item["answer_fixed"] = normalize_answer_punct(item["answer"])
    return item


def make_sample(item):
    return SingleTurnSample(
        user_input=item["question"],
        response=item["answer_fixed"],
        retrieved_contexts=item["context_list"],
        reference=item["ground_truth"],
    )


def print_inputs(item):
    print(f"Q  问题       : {item['question']}")
    print(f"A  系统答案   : {item['answer_fixed'].strip()[:200]}")
    print(f"GT 标准答案   : {item['ground_truth'][:200]}")
    print(f"C  检回块数   : {len(item['context_list'])}")


# ───────────────────────── 指标 1：faithfulness ─────────────────────────
async def run_faith(item, llm):
    banner("指标 1/4  faithfulness 忠实度 = 有上下文依据的陈述数 / 总陈述数")
    print_inputs(item)
    faithfulness.llm = llm
    row = {"user_input": item["question"], "response": item["answer_fixed"],
           "retrieved_contexts": item["context_list"]}

    print("\n步骤① 评委把答案拆成原子陈述（消除代词、一句一事实）：")
    ss = await faithfulness._create_statements(row, callbacks=None)
    statements = []
    for c in ss.sentences:
        statements.extend(c.simpler_statements)
    for i, s in enumerate(statements, 1):
        print(f"   S{i}  {s}")

    print("\n步骤② 逐条对照检索块做蕴含判定（1=上下文能推出，0=推不出）：")
    verdicts = await faithfulness._create_verdicts(row, statements, callbacks=None)
    ok = 0
    for i, v in enumerate(verdicts.statements, 1):
        mark = "✅1" if v.verdict == 1 else "❌0"
        if v.verdict == 1:
            ok += 1
        print(f"   {mark}  {v.statement}")
        print(f"        评委理由: {v.reason}")

    total = len(verdicts.statements)
    print(f"\n步骤③ 算分: {ok} / {total} = {ok / total:.3f}" if total else "\n无陈述 → NaN")
    official = await faithfulness.single_turn_ascore(make_sample(item))
    print(f"        RAGAS 官方 single_turn_ascore = {official:.3f}")


# ───────────────────────── 指标 2：answer_relevancy ─────────────────────────
async def run_relev(item, llm, emb):
    banner("指标 2/4  answer_relevancy 相关性 = 答案反推问题 与 原问题 的 embedding 余弦相似度")
    print_inputs(item)
    answer_relevancy.llm = llm
    answer_relevancy.embeddings = emb
    answer_relevancy.strictness = 1

    print("\n步骤① 评委只看答案（不看问题！），反推：“这段话是在回答什么问题？”")
    out = await answer_relevancy.question_generation.generate(
        data=ResponseRelevanceInput(response=item["answer_fixed"]), llm=llm)
    print(f"   反推出的问题 : {out.question}")
    print(f"   是否含糊其辞 : {'是（直接记0分）' if out.noncommittal else '否'}")

    print("\n步骤② bge-m3 分别给【原问题】和【反推问题】编码，算余弦相似度：")
    sims = answer_relevancy.calculate_similarity(item["question"], [out.question])
    print(f"   cosine = {float(sims[0]):.3f}")
    score = float(sims.mean()) * int(not out.noncommittal)
    print(f"\n步骤③ 算分: 相似度均值 {float(sims.mean()):.3f} × 切题系数 "
          f"{int(not out.noncommittal)} = {score:.3f}")
    official = await answer_relevancy.single_turn_ascore(make_sample(item))
    print(f"        RAGAS 官方 single_turn_ascore = {official:.3f}")


# ───────────────────────── 指标 3：context_precision ─────────────────────────
async def run_precision(item, llm):
    banner("指标 3/4  context_precision 精确率 = 逐块判有用后，按排名算平均精确率 AP")
    print_inputs(item)
    context_precision.llm = llm

    contexts = item["context_list"]
    if not contexts:
        print("\n检回 0 块：没有东西可判，RAGAS 记 0/NaN。这就是拒答题 precision=0 的原因。")
        return

    print("\n步骤① 评委拿【问题 + 标准答案】逐块问：这块对得出答案有用吗？")
    verdict_list = []
    for k, ctx in enumerate(contexts, 1):
        vs = await context_precision.context_precision_prompt.generate_multiple(
            data=CP_QAC(question=item["question"], context=ctx,
                        answer=item["ground_truth"]),
            n=1, llm=llm)
        v = vs[0]
        verdict_list.append(1 if v.verdict else 0)
        head = ctx.strip().splitlines()[0][:38]
        print(f"   块{k} [{'✅有用' if v.verdict else '❌无用'}] 开头: {head}…")
        print(f"        评委理由: {v.reason}")

    print("\n步骤② 按检索排名手算 AP（相关块排得越靠前分越高）：")
    hits, terms = 0, []
    for i, rel in enumerate(verdict_list, 1):
        if rel:
            hits += 1
            terms.append(hits / i)
            print(f"   位置{i}: 相关 → Precision@{i} = {hits}/{i} = {hits / i:.3f}")
        else:
            print(f"   位置{i}: 无关 → 不贡献")
    ap = float(np.mean(terms)) if terms else 0.0
    print(f"\n步骤③ 算分: 相关位置 P@k 的均值 = "
          f"{' + '.join(f'{t:.2f}' for t in terms)} = {ap:.3f}" if terms else
          "\n步骤③ 无任何相关块 → 0.000")
    official = await context_precision.single_turn_ascore(make_sample(item))
    print(f"        RAGAS 官方 single_turn_ascore = {official:.3f}")


# ───────────────────────── 指标 4：context_recall ─────────────────────────
async def run_recall(item, llm):
    banner("指标 4/4  context_recall 召回率 = 标准答案(GT)的信息点能归因到检索块的比例")
    print_inputs(item)
    context_recall.llm = llm

    if not item["context_list"]:
        print("\n检回 0 块：GT 任何信息点都无处归因 → 0.000。")
        return

    print("\n步骤① 评委把【标准答案 GT】逐句拆开（注意：拆的是 GT，不是系统答案）：")
    out = await context_recall.context_recall_prompt.generate(
        data=CR_QCA(question=item["question"],
                    context="\n".join(item["context_list"]),
                    answer=item["ground_truth"]),
        llm=llm)
    ok = 0
    for i, c in enumerate(out.classifications, 1):
        mark = "✅覆盖" if c.attributed else "❌缺失"
        if c.attributed:
            ok += 1
        print(f"   信息点{i} {mark} | {c.statement}")
        print(f"           评委理由: {c.reason}")

    total = len(out.classifications)
    print(f"\n步骤② 算分: 被检索块覆盖 {ok} / GT共 {total} 个信息点 "
          f"= {ok / total:.3f}" if total else "\n评委未返回有效分类 → NaN")
    official = await context_recall.single_turn_ascore(make_sample(item))
    print(f"        RAGAS 官方 single_turn_ascore = {official:.3f}")


async def amain(args):
    item = load_sample(args.idx)
    llm = LangchainLLMWrapper(ChatOpenAI(
        model=conf.llm_model, api_key=conf.llm_api_key, base_url=conf.llm_base_url,
        temperature=0, timeout=180, max_tokens=4096))
    emb = LangchainEmbeddingsWrapper(OpenAIEmbeddings(
        model=conf.embedding_sf_model, api_key=conf.sf_api_key,
        base_url=conf.sf_base_url, check_embedding_ctx_length=False))

    runners = {
        "faith": lambda: run_faith(item, llm),
        "relev": lambda: run_relev(item, llm, emb),
        "precision": lambda: run_precision(item, llm),
        "recall": lambda: run_recall(item, llm),
    }
    order = ["faith", "relev", "precision", "recall"] if args.metric == "all" else [args.metric]
    for name in order:
        await runners[name]()
    print("\n" + "=" * 82)
    print("四个指标跑完。换题加 --idx 4（牛腱）或 --idx 11（品牌拒答）对比看。")
    print("=" * 82)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--metric", default="all",
                   choices=["faith", "relev", "precision", "recall", "all"])
    p.add_argument("--idx", type=int, default=0, help="四元组题号，0 起")
    a = p.parse_args()
    asyncio.run(amain(a))
