# scripts/evaluation/datasets/merge_v3.py
"""
把 v3 骨架（v2 冻结 50 题转写）与五个新撰批次合并为正式评估集主文件。

输入（同目录，缺一不可）：
  eval_questions_v3_skeleton.json        50 题（v2 种子，已完成 key_facts 人工复核）
  eval_questions_v3_batch_price.json     28 题
  eval_questions_v3_batch_product.json   26 题
  eval_questions_v3_batch_safety.json    25 题
  eval_questions_v3_batch_supply.json    22 题
  eval_questions_v3_batch_ops.json       19 题
  eval_questions_v3_batch_honesty.json   10 题
                                         合计 180 题

合并规则：
  1. 稳定排序：按 category 固定顺序（price→product→safety→supply→ops→honesty），
     组内保持"骨架题在前、批次题在后"的加载顺序；
  2. 仅保留 11 个正式 schema 字段，剥离审计字段（_verify/_review_note/_draft_note）；
  3. 去除批次 GT 的起草前缀"【待回原文核·组织成稿】"（该批 GT 均已逐条回原文核完）；
  4. 合并后自动调用 validate_eval_set.validate()，有 E 级错误则拒绝落盘。

冻结协议（eval_questions_v3_design.md §7）：主文件落盘后计算 SHA256 记录，
冻结后不得为提分改题/改 GT，修订只能发 v3.1。

用法：
  python merge_v3.py            # 合并+校验+落盘（已存在则覆盖前打印旧 hash）
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DST = HERE / "eval_questions_v3.json"

# 加载顺序即组内顺序：骨架题先于新撰批次题
SOURCES = [
    ("skeleton", "eval_questions_v3_skeleton.json"),
    ("price",    "eval_questions_v3_batch_price.json"),
    ("product",  "eval_questions_v3_batch_product.json"),
    ("safety",   "eval_questions_v3_batch_safety.json"),
    ("supply",   "eval_questions_v3_batch_supply.json"),
    ("ops",      "eval_questions_v3_batch_ops.json"),
    ("honesty",  "eval_questions_v3_batch_honesty.json"),
]

CATEGORY_ORDER = ["price", "product", "safety", "supply", "ops", "honesty"]
SCHEMA_FIELDS = ["id", "question", "ground_truth", "category", "qtype", "style",
                 "difficulty", "expected_mode", "source", "key_facts"]
DRAFT_PREFIX = "【待回原文核·组织成稿】"
INTERNAL_FIELDS = {"_verify", "_review_note", "_draft_note"}


def sha256_of(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main() -> None:
    tagged: list[tuple[int, dict]] = []  # (category序, 记录)
    counts: dict[str, int] = {}
    for tag, fname in SOURCES:
        path = HERE / fname
        if not path.exists():
            print(f"❌ 缺少输入文件: {path}")
            sys.exit(2)
        rows = json.load(open(path, encoding="utf-8"))
        counts[tag] = len(rows)
        for x in rows:
            tagged.append((CATEGORY_ORDER.index(x["category"]), x))
        print(f"  读入 {fname:42s} {len(rows):3d} 题")

    # 稳定排序：Python sort 保持同键元素原顺序，故组内保留"骨架→批次"次序
    tagged.sort(key=lambda t: t[0])
    merged_raw = [x for _, x in tagged]

    # 字段清洗
    cleaned: list[dict] = []
    stripped_prefix = 0
    for x in merged_raw:
        gt = x.get("ground_truth", "")
        if gt.startswith(DRAFT_PREFIX):
            gt = gt[len(DRAFT_PREFIX):]
            stripped_prefix += 1
        extra = set(x) - set(SCHEMA_FIELDS) - INTERNAL_FIELDS
        if extra:
            print(f"⚠️  {x.get('id')} 含 schema 外字段: {sorted(extra)}（不会进入主文件）")
        rec = {k: x[k] for k in SCHEMA_FIELDS if k in x}
        rec["ground_truth"] = gt
        cleaned.append(rec)

    # 落盘前校验
    sys.path.insert(0, str(HERE))
    import validate_eval_set as V
    errors, warnings, stats = V.validate(cleaned)
    if errors:
        print(f"\n❌ 校验未通过（{len(errors)} 错误），拒绝落盘：")
        for e in errors:
            print("  " + e)
        sys.exit(1)

    payload = json.dumps(cleaned, ensure_ascii=False, indent=2)
    if DST.exists():
        old_hash = sha256_of(DST.read_bytes())
        print(f"\n旧主文件 SHA256: {old_hash}（将被覆盖）")
    DST.write_text(payload, encoding="utf-8")
    h = sha256_of(DST.read_bytes())

    print(f"\n合并来源计数: {counts}")
    print(f"剥离起草前缀 GT: {stripped_prefix} 条")
    if warnings:
        print(f"警告 {len(warnings)} 条:")
        for w in warnings:
            print("  " + w)
    print(f"分组: {stats['categories']}")
    print(f"风格: {stats['styles']}")
    print(f"\n✅ 已落盘 {DST.name}（{len(cleaned)} 题）")
    print(f"SHA256: {h}")
    print("冻结协议：此后不得为提分改题/改 GT；修订须发 v3.1 并重新计算 hash。")


if __name__ == "__main__":
    main()
