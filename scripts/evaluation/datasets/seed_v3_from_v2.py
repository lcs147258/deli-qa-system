# scripts/evaluation/datasets/seed_v3_from_v2.py
"""
把冻结的 v2 50 题机械转换为 v3 schema 骨架（一次性种子脚本）。

- 旧 qtype 是 40 余种自由文本 -> 按关键词规则映射到 8 个受控 qtype；
- style 由旧 qtype 的"口语"标记 + 题面口语词推断；
- key_facts 由 ground_truth 按标点机械切分（2~5 条）；
- 任何拿不准的映射在记录里写 "_review_note"，人工过目后再并入正式 v3。

输出：scripts/evaluation/datasets/eval_questions_v3_skeleton.json（草稿，不覆盖任何冻结文件）。
"""
from __future__ import annotations

import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE / "eval_questions_v2.json"
DST = HERE / "eval_questions_v3_skeleton.json"

from validate_eval_set import DOCUMENTS  # 复用校验器的 9 文档清单

QTYPES = ["single_point", "multi_point", "combo", "cross_doc",
          "scenario", "scope_guard", "partial_refusal", "full_refusal"]

# 题面口语信号（书面问句通常只用"吗/如何/是否"，这些词在顾客口语里才出现）
COLLOQUIAL_RE = re.compile(r"[咋啥呗嘛嘞俺]|咋卖|啥价|啊$|呢$|有没|能不能|多久啊|到底|你们这")


def map_qtype(old: str) -> tuple[str, bool]:
    """返回(新qtype, 是否走了兜底默认规则)。"""
    t = old or ""
    # 1. 拒答两类（优先级最高）
    if any(k in t for k in ["部分可答", "敏感数字转人工", "期望谨慎行为", "可答+"]):
        return "partial_refusal", False
    if "拒答" in t:
        return "full_refusal", False
    # 2. 跨文档组合
    if "跨文档" in t:
        return "cross_doc", False
    # 3. 组合题（含跨表组合、三连问组合、价格+X）
    if "组合" in t:
        return "combo", False
    # 4. 场景/流程/应急
    if any(k in t for k in ["场景", "应急", "流程"]):
        return "scenario", False
    # 5. 适用范围辨析
    if "适用范围" in t:
        return "scope_guard", False
    # 6. 多点/对比/分渠道
    if any(k in t for k in ["多点", "对比", "分渠道", "双渠道"]):
        return "multi_point", False
    # 7. 明确单点（含"单点+口语"）
    if "单点" in t:
        return "single_point", False
    # 8. 真兜底：口语 / 规范依据 / 操作规范 / 制度要求 / 红线口径 / 分情况口径
    return "single_point", True


def infer_style(old_qtype: str, question: str) -> tuple[str, bool]:
    """返回(style, 是否纯启发式推断)。"""
    if "口语" in old_qtype:
        return "colloquial", False
    if COLLOQUIAL_RE.search(question):
        return "colloquial", True
    return "written", False


def infer_difficulty(qtype: str, style: str) -> str:
    if qtype in ("cross_doc", "scope_guard"):
        return "hard"
    if style == "colloquial" and qtype in ("multi_point", "combo"):
        return "hard"
    if qtype == "single_point" and style == "written":
        return "easy"
    return "medium"


def expected_mode_for(qtype: str) -> str:
    if qtype == "partial_refusal":
        return "either"
    if qtype == "full_refusal":
        return "fallback"
    return "rag"


_SENT_SPLIT = re.compile(r"[。！？；;\n]+")
_BULLET_RE = re.compile(r"^\s*(?:\d+\s*[.、)]\s*|[·•\-—]\s*)")


def split_clauses_outside_parens(text: str) -> list[str]:
    """按 、，, 切分，但跳过括号（）()内部，避免把括号里的举例列表切碎。"""
    clauses, buf, depth = [], [], 0
    pairs = {"（": 1, "(": 1, "）": -1, ")": -1}
    for ch in text:
        depth += pairs.get(ch, 0)
        if depth <= 0 and ch in "、，,":
            clauses.append("".join(buf)); buf = []
        else:
            buf.append(ch)
    if buf:
        clauses.append("".join(buf))
    return clauses


def split_key_facts(gt: str) -> tuple[list[str], bool]:
    """机械切分 GT 为 2~5 个信息点。返回(facts, 是否需要人工复核)。"""
    parts = [_BULLET_RE.sub("", p).strip()
             for p in _SENT_SPLIT.split(gt) if p.strip()]
    review = False
    if len(parts) > 5:
        parts, review = parts[:5], True
    elif len(parts) < 2:  # 只有一句：退而按句外顿号/逗号切（不切括号内举例）
        clauses = [c.strip() for c in split_clauses_outside_parens(gt) if c.strip()]
        if len(clauses) >= 2:
            parts, review = clauses[:5], True
        else:
            parts = [gt.strip(), "（待人工补充第 2 个信息点）"]
            review = True
    return parts, review


# ── 人工复核裁决（2026-10-13 骨架审计），按题面精确匹配；重跑种子时优先生效 ──
# 字段可覆盖 qtype / source；命中 qtype 覆盖即视为已人工裁定，不再出 qtype/style 复核。
REVIEW_OVERRIDES: dict[str, dict] = {
    "这个鸡辣不辣？不能吃辣买啥？": {"qtype": "combo"},                      # v3-017 两子问
    "门店里卤味陈列和存放温度有什么要求？": {"qtype": "multi_point"},         # v3-024 多条规范
    "员工健康证和晨检有什么要求？": {"qtype": "multi_point"},                 # v3-025 两项制度
    "外地能给我发货吗？你们怎么配送的？": {"qtype": "multi_point"},           # v3-034 可行性+方式
    "冷链车装货前后有什么卫生要求？": {"qtype": "multi_point"},              # v3-038 装货前/后多项
    "顾客吃了说不舒服，客服该怎么回应？": {"qtype": "scenario"},             # v3-044 客诉应急场景
    "八大拌肉料多少钱一包？": {"qtype": "partial_refusal"},                  # v3-047 规格可答+价格待补
    "你们活禽是哪家供应商供的？冷链车规定运输温度是几度？": {"qtype": "partial_refusal"},  # v3-050
    "怎么减少门店卤味报损？给我点管理方法。": {
        "source": "产品与规格手册.md 第八章 + 门店运营_企业访谈补充.md 第二章（边界）"},
    "猪头肉冷藏到底能放几天？给我个准数。": {
        "source": "产品与规格手册.md 第八章 + 产品知识_企业访谈补充.md 第四章"},
    # ── 审计后裁定"维持 single_point"的边界题（2026-10-13 人工确认）──
    "买回去能放多久啊？": {"qtype": "single_point"},          # v3-018 分情况口径=单一事实单元
    "我花生过敏，你们东西里有含过敏原的吗？": {"qtype": "single_point"},  # v3-020
    "卤味常温能放多久？": {"qtype": "single_point"},          # v3-022
    "冷藏后的卤味怎么加热？": {"qtype": "single_point"},      # v3-023
    "你们卤东西怎么保证烧熟煮透？": {"qtype": "single_point"},  # v3-027
    "变质的或者当天过期的食品怎么处理？": {"qtype": "single_point"},  # v3-031
}

# 题面口语词启发式结果已于 2026-10-13 逐条审计（12/12 正确），此后 v2 种子不再出 style 复核。
STYLE_HEURISTIC_AUDITED = True


def main():
    rows = json.load(open(SRC, encoding="utf-8"))
    out, notes = [], []
    mapping_stat: dict[str, set] = {}

    for i, x in enumerate(rows, 1):
        old_qt = x.get("qtype", "")
        qtype, qtype_default = map_qtype(old_qt)
        mapping_stat.setdefault(qtype, set()).add(old_qt)
        style, style_guessed = infer_style(old_qt, x["question"])
        source = x.get("source", "")
        facts, facts_review = split_key_facts(x.get("ground_truth", ""))

        # 应用人工裁决
        override = REVIEW_OVERRIDES.get(x["question"])
        if override:
            if "qtype" in override:
                qtype, qtype_default, style_guessed = override["qtype"], False, False
            if "source" in override:
                source = override["source"]

        difficulty = infer_difficulty(qtype, style)

        review = []
        if not any(d in source for d in DOCUMENTS):
            review.append(f"source 用了简称/跨文档写法'{source[:30]}'，请写全文档名")
        if qtype_default:
            review.append(f"qtype 按兜底规则映射自'{old_qt}'，请确认")
        if style_guessed and not STYLE_HEURISTIC_AUDITED:
            review.append("style 由题面口语词启发式推断，请确认")
        if facts_review:
            review.append("key_facts 为机械切分，请按信息点核对")

        rec = {
            "id": f"v3-{i:03d}",
            "question": x["question"],
            "ground_truth": x["ground_truth"],
            "category": x["category"],
            "qtype": qtype,
            "style": style,
            "difficulty": difficulty,
            "expected_mode": expected_mode_for(qtype),
            "source": source,
            "key_facts": facts,
        }
        if review:
            rec["_review_note"] = "；".join(review)
            notes.append((rec["id"], old_qt, qtype, rec["_review_note"]))
        out.append(rec)

    with open(DST, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    print(f"已生成骨架: {DST}（{len(out)} 题）\n")
    print("旧 qtype -> 新 qtype 归并情况：")
    for qt in QTYPES:
        olds = sorted(mapping_stat.get(qt, set()))
        print(f"  {qt:16s} <- {len(olds)} 种旧写法")
        for o in olds:
            print(f"      · {o}")

    from collections import Counter
    print("\n新分布：", dict(Counter(r["qtype"] for r in out)))
    print("风格：", dict(Counter(r["style"] for r in out)))
    print(f"难度：", dict(Counter(r["difficulty"] for r in out)))
    print(f"\n需人工复核 {len(notes)} 条：")
    for rid, old, new, note in notes:
        print(f"  {rid} [{old}] -> {new}：{note}")


if __name__ == "__main__":
    main()
