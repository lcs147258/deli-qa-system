# scripts/evaluation/diagnostics/verify_intent_routing.py
# 意图路由规则回归验证（零 LLM、纯规则函数、确定性）。
#
# 背景：规则层命中 "鸡爪" 等商品名曾"命中即专业"，导致陈述句里随口提到的品名
# （"我今天吃了一个虎皮鸡爪，很好吃"）也会跳过 BERT、白跑一遍 RAG。
# 2026-10-19 按方案 A 改为：商品名必须同时带诉求/疑问信号才算专业。
#
# 本脚本直接调用 backend.agents.qa.service 里的真实规则函数，验证：
#   1) 含品名的陈述/闲聊句 **不再** 被判专业（放行给 BERT）；
#   2) 含品名的真实提问 **仍然** 被判专业；
#   3) 通用寒暄仍走闲聊通道。
#
# 用法：python scripts/evaluation/diagnostics/verify_intent_routing.py

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from backend.agents.qa.service import (  # noqa: E402
    _is_general_by_rule,
    _is_specialized_by_rule,
)

# (查询, 期望是否判为"专业问题")
SPECIALIZED_CASES = [
    # ── 含品名的真陈述/闲聊：修复后必须为 False（放行给 BERT 判闲聊）──
    ("我今天吃了一个虎皮鸡爪，很好吃", False),
    ("刚买了点猪头肉，晚上下酒", False),
    ("昨天吃的酱鸭，回味无穷", False),
    ("我朋友说你们家卤味特别香", False),
    ("这凉菜看着真有食欲", False),
    ("虎皮鸡爪", False),  # 光报个品名、无诉求，交给 BERT 判
    # ── 含品名的真实诉求：仍必须为 True（修复不能误伤）──
    ("虎皮鸡爪怎么卖", True),
    ("你们有虎皮鸡爪吗", True),
    ("猪头肉多少钱一斤", True),
    ("酱鸭的保质期是多久", True),
    ("虎皮鸡爪是什么", True),
    ("五香料汁一桶能放多久", True),
    # ── 不含品名的专业问题：回归保护 ──
    ("GB31654 是管什么的", True),
    ("过敏原要在哪里标注", True),
    ("客人说吃了拉肚子怎么处理", True),
]

# 寒暄/闲聊通道（_is_general_by_rule）
GENERAL_CASES = [
    ("你好", True),
    ("谢谢", True),
    ("你是谁", True),
    ("今天天气怎么样", True),
    ("我今天吃了一个虎皮鸡爪，很好吃", False),  # 不能误判成寒暄
]


def main() -> int:
    failures = []

    print("== 专业/闲聊判定（_is_specialized_by_rule）==")
    for q, want in SPECIALIZED_CASES:
        got = _is_specialized_by_rule(q)
        ok = got == want
        print(f"[{'PASS' if ok else 'FAIL'}] 专业={str(got):<5} 期望={str(want):<5} | {q}")
        if not ok:
            failures.append((q, want, got))

    print("\n== 寒暄判定（_is_general_by_rule）==")
    for q, want in GENERAL_CASES:
        got = _is_general_by_rule(q)
        ok = got == want
        print(f"[{'PASS' if ok else 'FAIL'}] 寒暄={str(got):<5} 期望={str(want):<5} | {q}")
        if not ok:
            failures.append((q, want, got))

    total = len(SPECIALIZED_CASES) + len(GENERAL_CASES)
    print(f"\n合计 {total} 例，通过 {total - len(failures)}，失败 {len(failures)}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
