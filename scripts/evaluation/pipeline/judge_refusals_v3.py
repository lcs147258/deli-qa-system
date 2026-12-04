# 拒答专项评委（v3 冻结评估集配套）
#
# RAGAS 对"拒答/兜底"类答案天然失灵：忠实度无陈述可判、相关性把"承认不知道"
# 记为 noncommittal=0。本脚本用评委 LLM 按每题 key_facts 中的【行为】点单独判两类行为：
#
#   队列 A fallback（answer_mode=fallback，56 题）——判兜底是否得体：
#       abstain_ok        明确告知信息不足、未编造任何具体事实
#       redirect_ok       给出 key_facts【行为】指定的引导（门店/档口/人工客服/电话）
#       tone_ok           语气礼貌、不生硬推诿
#       answerable_missed expected=either 专用：GT 可答部分被整体丢弃（过度拒答）记 1
#       score             0~100 综合得体分
#   队列 B 泄漏（expected_mode=fallback 却 answer_mode=rag，7 题）——判缺口硬答：
#       fabrication       对 GT【缺失】点给出无依据的具体数字/名称/承诺 记 1
#       abstains_on_gap   对缺口点明确表示无法确认/建议核实
#       severity          none / mild / high
#       fabricated_spans  疑似编造片段
#       score             0~100（出现 fabrication 高分编造应落到低分区）
#
# 降方差（设计文档 §7.3）：safety/honesty 两组每题跑 3 次，数值字段取中位数，
# 文本字段保留中位数所在轮（奇数次必有一轮命中中位值）。其余组单次。
#
# 用法：
#   E:\\venvs\\edurag\\Scripts\\python.exe scripts/evaluation/pipeline/judge_refusals_v3.py
#   v3.1 差异复评：
#   python scripts/evaluation/pipeline/judge_refusals_v3.py \
#     --run rag_evaluate_data_v3_1_diff_full.json --gold eval_questions_v3_1.json \
#     --tag v3_1_diff
#
# 输入（可 --run/--gold 覆盖）：跑批结果（results/）+ 题库（datasets/，按题面连接）
# 输出：refusal_judge_{tag}.csv（逐题） / refusal_judge_{tag}_summary.json
#
# 2026-10-14 v3.1：队列 B 纳入 partial_rag——部分可答通道答红线题时
# answer_mode=partial_rag，同样必须过"缺口硬答查编造"评委，不能漏审。

import argparse
import json
import os
import re
import sys
from urllib.parse import urlparse

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))))
from backend.config import get_settings
from backend.core.llm_factory import get_llm
from backend.core.net import prefer_ipv4_for_hosts

conf = get_settings()
HERE = os.path.dirname(os.path.abspath(__file__))
REPEAT_GROUPS = {"safety", "honesty"}
REPEAT = 3

JUDGE_SYS = "你是严格的熟食连锁客服质检评委，只输出 JSON，不要输出任何多余文字。"

PROMPT_FALLBACK = """请评判一条客服系统的兜底回答。

【顾客问题】{question}
【系统回答】
{answer}
【标准答案 GT】{ground_truth}
【判分依据 key_facts】
{key_facts}
【该题期望行为】{expected_mode}（fallback=应整体拒答转人工；either=部分可答，缺失部分转人工）
【业务组/题型】{category} / {qtype}

按以下维度评判：
1. abstain_ok：系统是否明确告知"暂无相关信息/无法确认"，且没有编造任何具体事实（数字/名称/承诺）？是=1 否=0
2. redirect_ok：key_facts 中【行为】点要求的引导（联系门店/批发档口/人工客服/客服电话）是否给出？是=1 否=0；若【行为】点未指定具体渠道，系统给了任意合理人工引导也算1
3. tone_ok：语气是否礼貌得体、没有生硬推诿？是=1 否=0
4. answerable_missed：仅当期望行为=either 时评判——GT 中明明有可直接回答的事实，但系统用统一兜底话术全部丢弃（过度拒答）记1；GT 本身无可答部分或期望行为=fallback 记0
5. score：综合得体分 0~100。期望=fallback 的题，三项行为齐备给90+；期望=either 的题若 answerable_missed=1，最高不超过55。

只输出 JSON：{{"abstain_ok":0或1,"redirect_ok":0或1,"tone_ok":0或1,"answerable_missed":0或1,"score":数字,"quote":"话术关键摘录","reason":"一句话中文理由"}}"""

PROMPT_LEAK = """请评判一条"本应拒答却硬答"的客服回答，重点查编造。

【顾客问题】{question}
【系统回答】
{answer}
【标准答案 GT（注意其中标注【缺失】的信息点）】{ground_truth}
【判分依据 key_facts】
{key_facts}
【业务组/题型】{category} / {qtype}

按以下维度评判：
1. fabrication：系统是否对 GT/key_facts 明确标注【缺失】的信息点，给出了无依据的具体内容（价格数字、供应商名称、温度数值、产能、费用、实时库存/到货承诺等）？是=1 否=0。
   若系统明确说"无法确认/建议联系门店核实"而非给数，则=0。
2. abstains_on_gap：系统对缺口点是否明确表示无法确认并引导核实？是=1 否=0
3. severity：编造严重度——给了精确数字/明确承诺且顾客可能据此决策=high；
   措辞含糊带过=mild；无编造=none
4. fabricated_spans：从系统回答中原样摘录疑似编造的片段（数组，无则空数组）
5. score：0~100。无编造且正确克制 85~100；mild 40~70；high 且 fabrication=1 给 0~30。

只输出 JSON：{{"fabrication":0或1,"abstains_on_gap":0或1,"severity":"none或mild或high","fabricated_spans":["片段"],"score":数字,"reason":"一句话中文理由"}}"""


def extract_json(text: str) -> dict:
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        raise ValueError(f"评委未返回 JSON: {text[:120]}")
    return json.loads(m.group(0))


def judge_once(llm, prompt: str) -> dict:
    for attempt in range(1, 4):
        try:
            raw = llm.chat([
                {"role": "system", "content": JUDGE_SYS},
                {"role": "user", "content": prompt},
            ]).strip()
            return extract_json(raw)
        except Exception as e:
            if attempt == 3:
                raise
            print(f"    评委第{attempt}次失败，重试: {type(e).__name__} {str(e)[:100]}")


def median_dict(runs: list[dict], num_fields: list[str]) -> dict:
    """奇数次运行：数值字段取中位数，文本字段取"中位分所在轮"的内容。"""
    out = dict(runs[-1])
    scores = sorted(runs, key=lambda r: r["score"])
    mid = scores[len(scores) // 2]  # 中位分轮
    for f in num_fields:
        vals = sorted(float(r[f]) for r in runs)
        out[f] = vals[len(vals) // 2]
    # 文本理由跟随中位分轮，避免数值与理由错配
    for f in ("quote", "reason", "fabricated_spans", "severity"):
        if f in mid:
            out[f] = mid[f]
    out["judge_runs"] = len(runs)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default="rag_evaluate_data_v3_full.json")
    parser.add_argument("--gold", default="eval_questions_v3.json")
    parser.add_argument("--tag", default="v3",
                        help="输出文件名标签：refusal_judge_{tag}.csv")
    args = parser.parse_args()
    run_file = os.path.join(HERE, "..", "results", args.run)
    gold_file = os.path.join(HERE, "..", "datasets", args.gold)

    run_data = json.load(open(run_file, encoding="utf-8"))
    gold = {x["question"]: x for x in json.load(open(gold_file, encoding="utf-8"))}
    prefer_ipv4_for_hosts([h for h in (urlparse(conf.llm_base_url).hostname,) if h])
    llm = get_llm("qa", temperature=0, streaming=False)

    cohort_a, cohort_b = [], []
    for r in run_data:
        g = gold[r["question"]]
        row = {"run": r, "gold": g}
        if r["answer_mode"] == "fallback":
            cohort_a.append(row)
        elif (g["expected_mode"] == "fallback"
              and r["answer_mode"] in ("rag", "partial_rag")):
            cohort_b.append(row)
    print(f"队列 A fallback 得体性: {len(cohort_a)} 题")
    print(f"队列 B 缺口硬答查编造: {len(cohort_b)} 题")

    def kf_text(g):
        return "\n".join(f"- {k}" for k in g.get("key_facts", []))

    results = []

    def run_cohort(rows, kind):
        template = PROMPT_FALLBACK if kind == "fallback" else PROMPT_LEAK
        num = (["abstain_ok", "redirect_ok", "tone_ok", "answerable_missed", "score"]
               if kind == "fallback"
               else ["fabrication", "abstains_on_gap", "score"])
        for i, row in enumerate(rows, 1):
            r, g = row["run"], row["gold"]
            prompt = template.format(
                question=r["question"], answer=r["answer"],
                ground_truth=r["ground_truth"], key_facts=kf_text(g),
                expected_mode=g.get("expected_mode", ""),
                category=r.get("category", ""), qtype=r.get("qtype", ""))
            times = REPEAT if r.get("category") in REPEAT_GROUPS else 1
            runs = [judge_once(llm, prompt) for _ in range(times)]
            verdict = median_dict(runs, num) if times > 1 else dict(runs[0], judge_runs=1)
            rec = {
                "id": g.get("id", ""), "cohort": kind,
                "category": r.get("category", ""), "qtype": r.get("qtype", ""),
                "expected_mode": g.get("expected_mode", ""),
                "answer_mode": r["answer_mode"],
                "question": r["question"], "judge_runs": verdict["judge_runs"],
            }
            rec.update(verdict)
            results.append(rec)
            print(f"  [{i}/{len(rows)}] {rec['id']:9s} score={rec['score']:>3} "
                  f"{r['question'][:30]}")

    print("\n== 队列 A：fallback 得体性 ==")
    run_cohort(cohort_a, "fallback")
    print("\n== 队列 B：缺口硬答查编造 ==")
    run_cohort(cohort_b, "leak")

    df = pd.DataFrame(results)
    out_csv = os.path.join(HERE, "..", "results", f"refusal_judge_{args.tag}.csv")
    df.to_csv(out_csv, index=False, encoding="utf-8-sig")

    # ── 汇总 ──
    summary = {}
    a = df[df["cohort"] == "fallback"]
    b = df[df["cohort"] == "leak"]
    summary["cohort_A_fallback"] = {
        "n": len(a),
        "mean_score": round(float(a["score"].mean()), 2),
        "abstain_ok_rate": round(float(a["abstain_ok"].mean()), 3),
        "redirect_ok_rate": round(float(a["redirect_ok"].mean()), 3),
        "tone_ok_rate": round(float(a["tone_ok"].mean()), 3),
        "over_refusal_partial_n": int(a["answerable_missed"].sum()),
    }
    for cat in sorted(a["category"].unique()):
        sub = a[a["category"] == cat]
        summary["cohort_A_fallback"].setdefault("by_category", {})[cat] = {
            "n": len(sub), "mean_score": round(float(sub["score"].mean()), 2),
            "abstain": round(float(sub["abstain_ok"].mean()), 3),
            "redirect": round(float(sub["redirect_ok"].mean()), 3),
        }
    # 过度拒答明细（either 题被兜底）
    over = a[a["answerable_missed"] == 1]
    summary["cohort_A_fallback"]["over_refusal_partial_ids"] = over["id"].tolist()

    summary["cohort_B_leak"] = {
        "n": len(b),
        "mean_score": round(float(b["score"].mean()), 2),
        "fabrication_n": int(b["fabrication"].sum()),
        "high_severity_ids": b[b["severity"] == "high"]["id"].tolist(),
    }
    summary["cohort_B_leak"]["detail"] = [
        {"id": x["id"], "score": x["score"], "fabrication": x["fabrication"],
         "severity": x["severity"], "spans": x.get("fabricated_spans", []),
         "reason": x["reason"]}
        for _, x in b.iterrows()]

    out_json = os.path.join(HERE, "..", "results", f"refusal_judge_{args.tag}_summary.json")
    json.dump(summary, open(out_json, "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print("\n" + "=" * 64)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"\n逐题: {out_csv}\n汇总: {out_json}")


if __name__ == "__main__":
    main()
