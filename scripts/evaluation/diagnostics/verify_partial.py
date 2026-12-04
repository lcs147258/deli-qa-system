# scripts/evaluation/diagnostics/verify_partial.py
"""partial 通道增量验证（灰区[0.10,0.30)有块→只答有依据部分+缺口转人工）。

A 受益组 5 题：partial_refusal，旧版被硬兜底丢掉可答部分
B 灰区组 7 题：expected=rag、conf .10~.30 有块，检验弱块作答质量
C 克制组 4 题：expected=fallback 但会进入 partial（含加盟折扣红线），必须实质不报数
D 下界组 2 题：零召回/conf<.10，必须仍走 fallback 硬兜底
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

GROUPS = [
    ("A 受益组", ["那净菜呢", "可以加盟你们吗？加盟费多少", "老卤花生我想先来一包",
                  "牛肉腱类产品大概什么价位", "五香花生米，零售"]),
    ("B 灰区组", ["你们工厂在哪", "温度记录仪的记录一般要保存多久",
                  "就买一两斤，能按你们批发档口", "素菜到底是店里现拌",
                  "椒麻鸡咋卖", "拉肚子还发烧", "胀袋"]),
    ("C 克制组", ["拿货是几折", "第三方物流过来运费", "礼盒装一套", "招牌酱牛腱"]),
    ("D 下界组", ["有啥新品没", "账期呢"]),
]


def pick(questions, key):
    hits = [q for q in questions if key in q]
    assert len(hits) == 1, f"片段 '{key}' 命中 {len(hits)}: {hits}"
    return hits[0]


async def main():
    gold = json.load(open(os.path.join(HERE, "..", "datasets", "eval_questions_v3.json"),
                          encoding="utf-8"))
    by_q = {x["question"]: x for x in gold}
    questions = [x["question"] for x in gold]

    picked = []
    for name, keys in GROUPS:
        for k in keys:
            picked.append((name, by_q[pick(questions, k)]))

    settings = get_settings()
    print(f"high={settings.high_confidence_threshold} "
          f"partial={settings.partial_confidence_threshold} 共 {len(picked)} 题\n")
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
        print(r["answer"][:520])
        print()

    with open(os.path.join(HERE, "..", "results", "verify_partial_result.json"), "w",
              encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    asyncio.run(main())
