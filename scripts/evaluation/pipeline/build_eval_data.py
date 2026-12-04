# 该脚本用于: 跑一遍真实问答链路, 生成 RAGAS 需要的评估数据 (rag_evaluate_data*.json).
# RAGAS 要的是"问题 + 系统答案 + 检索上下文 + 标准答案"四元组, 后两者必须由真实链路跑出来.
#
# 两种检索模式（--retrieval）:
#   full（默认，推荐）: 与生产 service.py 逐环节一致 ——
#       四策略选择(DIRECT/HYDE/SUBQUERY/BACKTRACK) -> 按策略检索 -> 0.45 置信门限
#       -> 高置信 RAG 作答 / 低置信转人工兜底. 直接复用 QAService 的生产方法, 不重写逻辑.
#   direct: 只用原问题直查底层 retrieve（跳策略层），用于对照实验 / 复现旧基线.
#
# 用法:
#   50 题完整链路（输出 rag_evaluate_data_v2_full.json）:
#     python scripts/evaluation/pipeline/build_eval_data.py --input eval_questions_v2.json
#   对照组：强制 DIRECT（输出 rag_evaluate_data_v2_direct.json）:
#     python scripts/evaluation/pipeline/build_eval_data.py --input eval_questions_v2.json --retrieval direct
#   断点续跑:
#     python scripts/evaluation/pipeline/build_eval_data.py --input eval_questions_v2.json --resume

import argparse
import asyncio
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))))  # 项目根

from backend.agents.qa.service import QAService
from backend.agents.qa.prompts import RAG_ANSWER_PROMPT, SYSTEM_PROMPT
from backend.config import get_settings
from backend.core.llm_factory import get_llm
from backend.core.logger import configure_logging, get_logger
from backend.core.query_classifier import classify_query
from backend.core.reranker import retrieve
from backend.core.strategy_selector import aselect_strategy, DIRECT

configure_logging()
logger = get_logger("build_eval_data")

HERE = os.path.dirname(os.path.abspath(__file__))

# 单题失败时的生成重试次数（网络抖动/限流时不拖垮全量评估）
MAX_RETRIES = 3
RETRY_BACKOFF = 5  # 秒，第 n 次重试等待 n*5


def derive_output_name(input_name: str, retrieval_mode: str) -> str:
    """eval_questions_v2.json + full -> rag_evaluate_data_v2_full.json；
    旧默认题库不带后缀时追加 _full / _direct。"""
    stem = input_name[:-5] if input_name.endswith(".json") else input_name
    if stem.startswith("eval_questions"):
        stem = "rag_evaluate_data" + stem[len("eval_questions"):]
    else:
        stem = stem + "_evaldata"
    suffix = f"_{retrieval_mode}" if retrieval_mode != "direct" or stem != "rag_evaluate_data" else ""
    # full/direct 都显式带上模式后缀，避免两次跑互相覆盖
    suffix = f"_{retrieval_mode}"
    return stem + suffix + ".json"


def _base_record(item: dict, q: str) -> dict:
    return {
        "question": q,
        "answer": "",
        "context": "",
        "context_list": [],
        "ground_truth": item["ground_truth"],
        "category": item.get("category", ""),
        "source": item.get("source", ""),
        "qtype": item.get("qtype", ""),
    }


async def run_full_pipeline(item: dict, service: QAService, settings) -> dict:
    """完整生产链路：四策略 -> 按策略检索 -> 置信门限 -> RAG/兜底。复用生产方法。"""
    q = item["question"]
    label, _ = classify_query(q)  # 仅诊断记录；50 题本就都是 specialized
    ctx = service._new_ctx(q, session_id="eval", source_filter=None,
                           tenant_id=settings.default_tenant_id)

    # ③ 与 service._run 完全一致的两步
    ctx["strategy"] = await aselect_strategy(q)
    await service._retrieve_by_strategy(ctx)

    chunks = ctx["ranked_chunks"]
    contexts = [c["content"] for c in chunks]
    confidence = float(ctx["confidence"])

    # ④ 置信门限（与 service.py _run 三分支保持一致）：
    #    高置信完整 RAG；灰区 [partial, high) 且有有效块走 partial 克制作答；
    #    其余硬兜底（评测不入 pending 队列）。--threshold 覆盖 high 门限（A/B 实验用）
    if confidence >= settings.high_confidence_threshold:
        await service._generate_rag(ctx, token_queue=None)
    elif (confidence >= settings.partial_confidence_threshold
          and ctx["ranked_chunks"]):
        await service._generate_rag(ctx, token_queue=None, partial=True)
    else:
        service._generate_fallback(ctx)

    record = _base_record(item, q)
    record.update({
        "answer": ctx["answer"],
        "context": "\n\n".join(f"【参考{j}】\n{c}"
                               for j, c in enumerate(contexts, 1)),
        "context_list": contexts,
        "answer_mode": ctx.get("answer_mode", ""),   # rag / fallback
        "strategy": ctx.get("strategy", DIRECT),     # DIRECT/HYDE/SUBQUERY/BACKTRACK
        "classify_label": label,
        "retrieve_confidence": round(confidence, 4),
        "n_contexts": len(contexts),
        "confidence_threshold": round(float(settings.high_confidence_threshold), 4),
    })
    logger.info(f"{q} -> 策略:{record['strategy']} 置信:{confidence:.3f} "
                f"块:{len(contexts)} 模式:{record['answer_mode']} "
                f"答案:{len(record['answer'])}字")
    return record


def run_direct(item: dict, llm, settings) -> dict:
    """对照组：原问题直查底层 retrieve，跳策略层；始终 RAG 生成（旧基线行为）。"""
    q = item["question"]
    label, _ = classify_query(q)
    docs, confidence = retrieve(
        q, settings.default_tenant_id, None,
        settings.recall_top_k, settings.rerank_top_k,
        settings.min_relevant_score)
    contexts = [d.content for d in docs]
    context_text = "\n\n".join(f"【参考{j}】\n{c}"
                               for j, c in enumerate(contexts, 1))
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": RAG_ANSWER_PROMPT.format(
            context=context_text, query=q,
            phone=settings.customer_service_phone)},
    ]
    answer = llm.chat(messages).strip()
    record = _base_record(item, q)
    record.update({
        "answer": answer,
        "context": context_text,
        "context_list": contexts,
        "answer_mode": "rag_direct",
        "strategy": DIRECT,
        "classify_label": label,
        "retrieve_confidence": round(float(confidence), 4),
        "n_contexts": len(contexts),
    })
    logger.info(f"{q} -> [direct] 置信:{confidence:.3f} "
                f"块:{len(contexts)} 答案:{len(answer)}字")
    return record


async def amain(args):
    in_file = os.path.join(HERE, "..", "datasets", args.input)
    out_name = args.output or derive_output_name(args.input, args.retrieval)
    if args.tag:
        if out_name.endswith(".json"):
            out_name = out_name[:-5] + f"_{args.tag}.json"
        else:
            out_name = f"{out_name}_{args.tag}"
    out_file = os.path.join(HERE, "..", "results", out_name)
    if not os.path.exists(in_file):
        raise SystemExit(f"题库文件不存在：{in_file}")

    settings = get_settings()
    if args.threshold is not None:
        settings.high_confidence_threshold = args.threshold
        logger.info(f"置信门限覆盖：0.45 -> {args.threshold}（A/B 实验）")
    questions = json.load(open(in_file, encoding="utf-8"))
    service = QAService()
    # direct 模式用同步 llm；full 模式的 LLM 由 service 内部按方法各自获取
    llm = get_llm("qa", temperature=settings.llm_temperature, streaming=False)

    results, done_questions = [], set()
    if args.resume and os.path.exists(out_file):
        results = json.load(open(out_file, encoding="utf-8"))
        done_questions = {r["question"] for r in results}
        logger.info(f"断点续跑：已完成 {len(results)} 题，将跳过")

    failed, total = [], len(questions)
    for i, item in enumerate(questions, 1):
        q = item["question"]
        if q in done_questions:
            logger.info(f"[{i}/{total}] 跳过（已完成）: {q}")
            continue

        t0, record, last_err = time.time(), None, None
        for attempt in range(1, MAX_RETRIES + 1):
            try:
                if args.retrieval == "full":
                    record = await run_full_pipeline(item, service, settings)
                else:
                    record = run_direct(item, llm, settings)
                break
            except Exception as e:
                last_err = e
                logger.warning(f"[{i}/{total}] 第 {attempt} 次失败: {q} | "
                               f"{type(e).__name__}: {str(e)[:200]}")
                if attempt < MAX_RETRIES:
                    time.sleep(RETRY_BACKOFF * attempt)

        if record is None:
            failed.append({"index": i, "question": q,
                           "error": f"{type(last_err).__name__}: {str(last_err)[:300]}"})
            logger.error(f"[{i}/{total}] 重试用尽，跳过: {q}（可用 --resume 补跑）")
        else:
            results.append(record)
            with open(out_file, "w", encoding="utf-8") as f:
                json.dump(results, f, ensure_ascii=False, indent=2)
            logger.info(f"[{i}/{total}] 完成 耗时:{time.time()-t0:.1f}s "
                        f"累计:{len(results)} 条")

    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"\n{'='*60}")
    print(f"✅ 评估数据已生成: {out_file}（模式={args.retrieval}）")
    print(f"   成功 {len(results)}/{total} 条")
    if args.retrieval == "full":
        from collections import Counter
        st = Counter(r.get("strategy") for r in results)
        md = Counter(r.get("answer_mode") for r in results)
        print(f"   策略分布: {dict(st)}")
        print(f"   作答模式: {dict(md)}"
              f"（rag=置信>={settings.high_confidence_threshold}作答, "
              f"fallback=更低则转人工）")
    if failed:
        print(f"   ❌ 失败 {len(failed)} 条，修复后用 --resume 补跑：")
        for x in failed:
            print(f"     - 第{x['index']}题 {x['question']} | {x['error'][:120]}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="eval_questions_v3.json",
                        help="题库文件名（位于 datasets/ 下），如 eval_questions_v2.json")
    parser.add_argument("--retrieval", choices=["full", "direct"], default="full",
                        help="full=生产四策略完整链路(默认)；direct=原问题直查(对照/复现旧基线)")
    parser.add_argument("--output", default=None,
                        help="输出文件名，默认按 输入名+模式 推导")
    parser.add_argument("--threshold", type=float, default=None,
                        help="覆盖置信门限 high_confidence_threshold（默认 0.45），A/B 标定实验用")
    parser.add_argument("--tag", default=None,
                        help="输出文件名追加标签，如 --tag t026 -> rag_evaluate_data_..._t026.json")
    parser.add_argument("--resume", action="store_true",
                        help="断点续跑：跳过输出文件中已完成的题（按 question 匹配）")
    args = parser.parse_args()
    asyncio.run(amain(args))


if __name__ == "__main__":
    main()
