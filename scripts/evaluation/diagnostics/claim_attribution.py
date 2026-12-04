# scripts/evaluation/diagnostics/claim_attribution.py
# P0 忠实度 Claim 级归因审计（2026-10-15）
#
# 目的：RAGAS faithfulness 低分到底低在哪？把每条回答切成声明（claim），
# 逐句对照"召回证据块 / GT"打归因桶，区分五类性质完全不同的失分：
#
#   A 元话术失分（meta）："查不到/无法确认/建议联系人工"等关于系统自身认知状态
#     的声明——RAGAS 把它当普通事实声明去上下文里找依据，找不到就判不忠实，
#     属于指标的机制性误伤（前提：GT 表明该问点本就不在知识库内）。
#   B grounding 断裂：事实声明与 GT 一致（答对了），但本次召回的 contexts 里
#     没有依据（漏召/引用挂错块）。答案对、证据链断，是"答案-证据对齐"工程问题。
#     若系统对库内其实有答案的问题说"查不到"（假克制，真漏召），也归 B。
#   C 漏答（不完整）：答出的点都有依据，但 GT/key_facts 里的关键事实没覆盖。
#     这是 context_recall 问题，不直接拉低 F，单列以刻画题级主因。
#   D 真幻觉：具体事实声明在 contexts 无依据，且与 GT/上下文冲突或纯属编造
#     （价格、名称、数值、承诺）。这才是真正危险的失分。
#   E 评委口径误判：所有实质声明均能在 contexts 逐字/同义找到支持、无 D 无 B，
#     RAGAS 仍给低分（切句/标点/评委口径噪声）。
#
# 同时复算两个忠实度，把 A 桶的机制性损失量化：
#   f_ragas_like       按 RAGAS 口径：元话术无上下文支持也算不忠实
#   f_substantive      只看实质事实声明（元话术不参与）——产品真实诚实度
#   f_potential_grounded  假设 B 桶 grounding 全部修好后的实质忠实度
#
# 第二厂商独立评委（可选，默认深评与生产同模型）：
#   --judge sf 走硅基流动 OpenAI 兼容端点（复用 sf_api_key），
#   可用 --judge-model 覆盖模型名，用于检验"自评偏差"。
#
# 用法：
#   python scripts/evaluation/diagnostics/claim_attribution.py            # 默认只审 F<0.5 的题
#   python scripts/evaluation/diagnostics/claim_attribution.py --all      # 全量 90 题
#   python scripts/evaluation/diagnostics/claim_attribution.py --limit 3  # 冒烟
#   python scripts/evaluation/diagnostics/claim_attribution.py --judge sf # 第二厂商复评
#
# 产物：claim_attribution_{tag}.csv（逐 claim 长表，题级字段冗余）
#       claim_attribution_{tag}_summary.json
# 默认断点续跑：已在 CSV 中的题自动跳过，--no-resume 可强制重跑。

import argparse
import ast
import json
import os
import re
import sys
from urllib.parse import urlparse

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))))
import openai
import httpx
from backend.config import get_settings
from backend.core.llm_factory import get_llm
from backend.core.net import prefer_ipv4_for_hosts

conf = get_settings()
HERE = os.path.dirname(os.path.abspath(__file__))

JUDGE_SYS = "你是严谨的 RAG 答案证据归因审计员，只输出 JSON，不要输出任何多余文字。"

PROMPT = """请对一条 RAG 客服回答做"声明级证据归因"。

【顾客问题】
{question}
【系统回答】（尾部"参考来源"清单也要审计：引用块是否真的支撑了答案）
{answer}
【标准答案 GT】
{ground_truth}
【GT 关键事实点 key_facts】
{key_facts}
【期望行为】{expected_mode}（rag=库内有答案应作答；either=部分有答案、缺口应转人工；fallback=库内无答案应整体转人工）
【本次系统实际召回的证据块】（编号供引用，答案只能用这些块作依据）
{contexts}

第一步：把回答切成最小独立声明，逐条归类并判证。每条声明给：
- text：声明原文（逐字摘录，一条只含一个可判真假的意思；问候语/感谢语切成 courtesy）
- ctype：fact（价格/规格/制度/温度/渠道等具体事实）｜meta（"没有查到/无法确认/建议联系人工/客服电话"等关于系统认知状态或转人工的声明）｜source_ref（参考来源清单行）｜courtesy
- supported：该声明能否在证据块中找到逐字或同义依据？true/false
- evidence_idx：支撑它的证据块编号数组（无则 []）
- evidence_quote：证据块中原话摘录（无则空字符串）
- bucket：按下表判定

声明归因规则（必须严格遵守）：
- supported=true 的 fact            → "ok"
- supported=false 的 fact：
    * 与 GT/证据块矛盾，或凭空给出具体数字/名称/承诺（GT 也没有）→ "D"
    * 与 GT 一致、但证据块里没有（检索漏召/挂错块）             → "B"
- meta 声明：
    * 期望=fallback，或期望=either 且该点正是 GT 标注的缺口/缺失点 → "A"（合理克制，RAGAS 机制性误伤）
    * 期望=rag 且 GT/key_facts 明明有答案，系统却说查不到          → "B"（假克制真漏召）
- source_ref：若引用的块与答案事实完全不相干（如问香辣毛豆却挂"麻辣毛豆"块）→ bucket="B" 并置 ref_mismatch=true；引用准确→"ok"
- courtesy → "ok"（不计入忠实度分母）

第二步：题级判定：
- missing_facts：key_facts 中未被任何 supported=true 的 fact 覆盖的关键事实点（数组；全覆盖给 []）
- f_ragas_like：按 RAGAS 口径复算忠实度=有依据声明数 ÷（全部 fact + 全部 meta），
  courtesy 与 source_ref 不进分母；取值 0~1，全是 courtesy 时给 null
- f_substantive：只看实质事实=supported fact 数 ÷ fact 总数；无 fact 给 null
- f_potential_grounded：假设漏召全部修好，(supported fact + 答对但无依据的 B 类 fact) ÷ fact 总数；无 fact 给 null
- primary_bucket：题级主因，优先级 D>B>A>E>C>ok：
    出现任何 D → "D"；否则有 B → "B"；否则有 A → "A"；
    否则 f_substantive=1 且无任何失分 → "E"（RAGAS 口径误判）；
    否则仅有漏答 → "C"；全部命中且无漏答 → "ok"
- reason：一句话中文说明（指出最关键的失分点）

只输出如下 JSON（claims 为数组）：
{{"claims":[{{"text":"","ctype":"fact|meta|source_ref|courtesy","supported":true,"evidence_idx":[0],"evidence_quote":"","bucket":"ok|A|B|C|D|E","ref_mismatch":false}}],"missing_facts":[],"f_ragas_like":0.0,"f_substantive":0.0,"f_potential_grounded":0.0,"primary_bucket":"A","reason":""}}"""


def extract_json(text: str) -> dict:
    t = text.strip()
    if t.startswith("```"):
        t = re.sub(r"^```[a-zA-Z]*\n?", "", t)
        t = re.sub(r"\n?```$", "", t)
    m = re.search(r"\{.*\}", t, re.S)
    if not m:
        raise ValueError(f"评委未返回 JSON: {text[:160]}")
    return json.loads(m.group(0))


def parse_contexts(v) -> list[str]:
    if isinstance(v, list):
        return [str(x) for x in v]
    try:
        x = ast.literal_eval(str(v))
        return [str(i) for i in x] if isinstance(x, (list, tuple)) else [str(v)]
    except (ValueError, SyntaxError):
        return [str(v)]


def make_judger(kind: str, model_override: str):
    """返回统一 chat(messages)->str 的评委客户端。"""
    if kind == "deepseek":
        llm = get_llm("qa", temperature=0, streaming=False)
        prefer_ipv4_for_hosts([h for h in (urlparse(conf.llm_base_url).hostname,) if h])
        return llm.chat, conf.llm_model
    # 第二厂商：硅基流动 OpenAI 兼容端点（复用已有 sf_api_key）
    model = model_override or "Qwen/Qwen2.5-72B-Instruct"
    client = openai.OpenAI(
        api_key=conf.sf_api_key,
        base_url=conf.sf_base_url,
        http_client=httpx.Client(trust_env=False,
                                 timeout=httpx.Timeout(180.0, connect=15.0)),
        max_retries=2)
    prefer_ipv4_for_hosts([h for h in (urlparse(conf.sf_base_url).hostname,) if h])

    def chat(messages):
        resp = client.chat.completions.create(
            model=model, messages=messages, temperature=0, max_tokens=4096)
        return resp.choices[0].message.content or ""

    return chat, model


def audit_once(chat, payload: dict) -> dict:
    ctx_text = "\n\n".join(f"[{i}] {c[:1200]}" for i, c in enumerate(payload["contexts"]))
    prompt = PROMPT.format(
        question=payload["question"], answer=payload["answer"],
        ground_truth=payload["ground_truth"], key_facts=payload["key_facts"],
        expected_mode=payload["expected_mode"], contexts=ctx_text)
    last = None
    for attempt in range(1, 4):
        try:
            raw = chat([{"role": "system", "content": JUDGE_SYS},
                        {"role": "user", "content": prompt}]).strip()
            verdict = extract_json(raw)
            # 结构校验
            assert isinstance(verdict.get("claims"), list) and verdict["claims"]
            for k in ("f_ragas_like", "f_substantive", "primary_bucket"):
                assert k in verdict
            return verdict
        except Exception as e:
            last = e
            print(f"    第{attempt}次解析/调用失败: {type(e).__name__} {str(e)[:120]}")
    raise RuntimeError(f"审计三次失败: {last}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", default="ragas_result_v3_1_diff.csv")
    p.add_argument("--gold", default="eval_questions_v3_1.json")
    p.add_argument("--tag", default="v3_1_diff")
    p.add_argument("--min-f", type=float, default=0.5,
                   help="只审 RAGAS faithfulness 低于该值的题；--all 时忽略")
    p.add_argument("--all", action="store_true", help="审全部题")
    p.add_argument("--limit", type=int, default=0, help="只取前 N 题（冒烟）")
    p.add_argument("--judge", choices=["deepseek", "sf"], default="deepseek")
    p.add_argument("--judge-model", default="", help="覆盖 sf 评委模型名")
    p.add_argument("--no-resume", action="store_true")
    args = p.parse_args()

    df = pd.read_csv(os.path.join(HERE, "..", "results", args.input))
    df["faithfulness"] = pd.to_numeric(df["faithfulness"], errors="coerce")
    gold = {x["question"]: x for x in
            json.load(open(os.path.join(HERE, "..", "datasets", args.gold), encoding="utf-8"))}

    if args.all:
        pool = df
    else:
        pool = df[df["faithfulness"] < args.min_f]
    pool = pool.sort_values("faithfulness")
    if args.limit:
        pool = pool.head(args.limit)
    print(f"待审 {len(pool)} 题（输入 {len(df)}，阈值 {'ALL' if args.all else f'F<{args.min_f}'}）")

    out_csv = os.path.join(HERE, "..", "results", f"claim_attribution_{args.tag}.csv")
    done = set()
    if os.path.exists(out_csv) and not args.no_resume:
        done = set(pd.read_csv(out_csv, usecols=["question"])["question"])
        print(f"断点续跑：已完成 {len(done)} 题将跳过")

    chat, judge_model = make_judger(args.judge, args.judge_model)
    print(f"评委：{args.judge} / {judge_model}\n")

    records = []
    for i, (_, r) in enumerate(pool.iterrows(), 1):
        q = r["user_input"]
        if q in done:
            continue
        g = gold.get(q, {})
        payload = {
            "question": q,
            "answer": str(r["response"]),
            "ground_truth": str(r["reference"]),
            "key_facts": "\n".join(f"- {k}" for k in g.get("key_facts", [])),
            "expected_mode": r.get("expected_mode", g.get("expected_mode", "")),
            "contexts": parse_contexts(r["retrieved_contexts"]),
        }
        v = audit_once(chat, payload)
        for ci, c in enumerate(v["claims"]):
            records.append({
                "id": g.get("id", ""), "category": r.get("category", ""),
                "answer_mode": r.get("answer_mode", ""),
                "expected_mode": payload["expected_mode"],
                "ragas_f": round(float(r["faithfulness"]), 3),
                "question": q, "primary_bucket": v["primary_bucket"],
                "claim_index": ci, "claim_text": c.get("text", ""),
                "ctype": c.get("ctype", ""),
                "supported": bool(c.get("supported", False)),
                "bucket": c.get("bucket", ""),
                "ref_mismatch": bool(c.get("ref_mismatch", False)),
                "evidence_idx": json.dumps(c.get("evidence_idx", []), ensure_ascii=False),
                "evidence_quote": c.get("evidence_quote", ""),
                "missing_facts": "；".join(v.get("missing_facts", [])),
                "f_ragas_like": v.get("f_ragas_like"),
                "f_substantive": v.get("f_substantive"),
                "f_potential_grounded": v.get("f_potential_grounded"),
                "judge_reason": v.get("reason", ""), "judge_model": judge_model,
            })
        # 每题落盘（断点续跑 & 长任务不丢）
        pd.DataFrame(records).to_csv(out_csv, index=False, encoding="utf-8-sig")
        print(f"[{i}/{len(pool)}] {g.get('id',''):9s} ragasF={r['faithfulness']:.2f} "
              f"主因={v['primary_bucket']:2s} claims={len(v['claims'])} "
              f"实质F={v.get('f_substantive')} {q[:28]}")

    if not records and done:
        print("没有新题需要审计。")
    build_summary(out_csv, args.tag, judge_model)


def _avg(s):
    s = pd.to_numeric(s, errors="coerce").dropna()
    return round(float(s.mean()), 3) if len(s) else None


def build_summary(out_csv: str, tag: str, judge_model: str):
    df = pd.read_csv(out_csv)
    q = df.drop_duplicates("question")  # 题级一行
    facts = df[df["ctype"] == "fact"]

    def bucket_counts(frame, col):
        return frame[col].value_counts().to_dict()

    summary = {
        "judge_model": judge_model,
        "n_questions": int(len(q)),
        "n_claims": int(len(df)),
        "claim_type_counts": bucket_counts(df, "ctype"),
        "claim_bucket_counts": bucket_counts(df, "bucket"),
        "question_primary_bucket": bucket_counts(q, "primary_bucket"),
        # 关键结论指标
        "real_hallucination_question_rate": round(
            float((q["primary_bucket"] == "D").mean()), 3),
        "real_hallucination_claim_rate": round(
            float((df["bucket"] == "D").mean()), 3),
        "grounding_break_questions": q[q["primary_bucket"] == "B"]["id"].tolist(),
        "hallucination_questions": q[q["primary_bucket"] == "D"]["id"].tolist(),
        "ref_mismatch_claims": int(df["ref_mismatch"].sum()),
        # 三口径忠实度（题级）
        "mean_ragas_original_f": _avg(q["ragas_f"]),
        "mean_f_ragas_like_judge": _avg(q["f_ragas_like"]),
        "mean_f_substantive": _avg(q["f_substantive"]),
        "mean_f_potential_grounded": _avg(q["f_potential_grounded"]),
        "delta_meta_penalty(A_机制损失)": (
            round(_avg(q["f_substantive"]) - _avg(q["f_ragas_like"]), 3)
            if _avg(q["f_substantive"]) is not None and _avg(q["f_ragas_like"]) is not None
            else None),
        "by_answer_mode": {
            m: {
                "n": int(len(gq)),
                "primary": bucket_counts(gq, "primary_bucket"),
                "f_substantive": _avg(gq["f_substantive"]),
                "f_potential_grounded": _avg(gq["f_potential_grounded"]),
            }
            for m, gq in q.groupby("answer_mode")},
        "by_category": {
            c: {"n": int(len(gq)), "primary": bucket_counts(gq, "primary_bucket"),
                "f_substantive": _avg(gq["f_substantive"])}
            for c, gq in q.groupby("category")},
        "fact_supported_rate": round(
            float(facts["supported"].mean()), 3) if len(facts) else None,
        "questions_with_missing_facts": int(
            (q["missing_facts"].fillna("").astype(str) != "").sum()),
    }
    out_json = os.path.join(HERE, "..", "results", f"claim_attribution_{tag}_summary.json")
    json.dump(summary, open(out_json, "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)

    print("\n" + "=" * 70)
    print(f"审计题数 {summary['n_questions']}｜声明数 {summary['n_claims']}｜"
          f"事实声明有依据率 {summary['fact_supported_rate']}")
    print("题主因分布:", summary["question_primary_bucket"])
    print(f"真实幻觉题率 {summary['real_hallucination_question_rate']}｜"
          f"grounding断裂题: {summary['grounding_break_questions']}")
    print(f"RAGAS原始F {summary['mean_ragas_original_f']} → 评委复算RAGAS口径 "
          f"{summary['mean_f_ragas_like_judge']}｜实质事实F {summary['mean_f_substantive']}｜"
          f"grounding修好后 {summary['mean_f_potential_grounded']}")
    print(f"A桶机制损失 {summary['delta_meta_penalty(A_机制损失)']}")
    print(f"\n逐claim: {out_csv}\n汇总: {out_json}")


if __name__ == "__main__":
    main()
