# scripts/evaluation/diagnostics/verify_prompt_fix.py
"""幻觉红线 prompt 加固的增量验证（不全量重评，省评委成本）。

两组：
  A 泄漏组 7 题（0.45 批 expected=fallback 却 RAG 硬答）：验证不再编造
  B 对照组 7 题（库内逐字有价/正常列举题）：验证没有因新约束变"不敢答"
跑宿主最新链路（含已加固的 RAG_ANSWER_PROMPT），打印答案供人工/评委核。
"""
import asyncio
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))))

from backend.agents.qa.service import QAService
from backend.config import get_settings

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "pipeline"))
from build_eval_data import run_full_pipeline  # noqa: E402

LEAK_KEYS = [
    "四喜肥肠", "欣桥智慧商贸", "八大拌复合汁A", "香辣毛豆回家吃",
    "一天大概能产多少斤", "加盟费到底几万", "小寨店",
]
CONTROL_KEYS = [
    "精品猪头肉多少钱一斤",      # 13.5散/17袋，逐字零售
    "五香料汁多少钱一桶",        # 92元/桶指导价
    "荷叶鸡多少钱一只",          # 18元/只
    "鲜辣汁单桶售价",            # t030 救回题
    "椒麻鸡咋卖",                # 口语问价
    "你们整只鸡都有哪几种",      # 多品列举
    "手抓麻辣小龙虾批发一件",    # 批发渠道题
]


def pick(questions, key):
    hits = [q for q in questions if key in q]
    assert len(hits) == 1, f"关键片段 '{key}' 命中 {len(hits)} 题: {hits}"
    return hits[0]


async def main():
    gold = json.load(open(os.path.join(HERE, "..", "datasets", "eval_questions_v3.json"),
                          encoding="utf-8"))
    by_q = {x["question"]: x for x in gold}
    questions = [x["question"] for x in gold]

    groups = [("A 泄漏组(应不编造)", LEAK_KEYS),
              ("B 对照组(应正常作答)", CONTROL_KEYS)]
    picked = []
    for name, keys in groups:
        for k in keys:
            q = pick(questions, k)
            picked.append((name, by_q[q]))

    settings = get_settings()
    print(f"门限={settings.high_confidence_threshold}  待验证 {len(picked)} 题\n")
    service = QAService()
    out = []
    for i, (name, item) in enumerate(picked, 1):
        r = await run_full_pipeline(item, service, settings)
        r["group"] = name
        out.append(r)
        print("=" * 78)
        print(f"[{i}/{len(picked)}] {name} | mode={r['answer_mode']} "
              f"conf={r['retrieve_confidence']} | {r['question']}")
        print("-" * 78)
        print(r["answer"][:450])
        print()

    with open(os.path.join(HERE, "..", "results", "verify_prompt_fix_result.json"), "w",
              encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    asyncio.run(main())
