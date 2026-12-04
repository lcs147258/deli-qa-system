# scripts/evaluation/datasets/validate_eval_set.py
"""
评估集 v3 落盘前自动校验（对应 eval_questions_v3_design.md §8）。

校验项：
  E1 总题数=180
  E2 category 配额（price40/product35/safety35/supply30/ops25/honesty15）
  E3 category × qtype 矩阵行列和精确配平
  E4 qtype/style/difficulty/expected_mode 枚举合法
  E5 source 非空且归属 9 个已知文档之一
  E6 key_facts 存在且长度 2~5
  E7 每个文档题数 >= 12
  E8 风格占比：colloquial+elliptical >= 38%（>=69/180），其中 colloquial >=30%
  E9 id 唯一；question 去重
  W1 题面泄漏粗检：question 中出现 key_facts/GT 里的数字实体（仅警告，拒答题可能误报）

退出码：有 E 级错误返回 1（可接 CI / pre-commit），仅警告返回 0。

用法：
  python scripts/evaluation/datasets/validate_eval_set.py
  python scripts/evaluation/datasets/validate_eval_set.py --file eval_questions_v3.json
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent

TOTAL = 180
CATEGORIES = ["price", "product", "safety", "supply", "ops", "honesty"]
CAT_QUOTA = {"price": 40, "product": 35, "safety": 35,
             "supply": 30, "ops": 25, "honesty": 15}
QTYPES = ["single_point", "multi_point", "combo", "cross_doc",
          "scenario", "scope_guard", "partial_refusal", "full_refusal"]
# category × qtype 配额矩阵（与设计文档 §3 完全一致）
MATRIX = {
    "price":   {"single_point": 10, "multi_point": 6, "combo": 8, "cross_doc": 2,
                "scenario": 0, "scope_guard": 2, "partial_refusal": 4, "full_refusal": 8},
    "product": {"single_point": 8, "multi_point": 7, "combo": 6, "cross_doc": 4,
                "scenario": 2, "scope_guard": 2, "partial_refusal": 2, "full_refusal": 4},
    "safety":  {"single_point": 6, "multi_point": 6, "combo": 4, "cross_doc": 6,
                "scenario": 8, "scope_guard": 5, "partial_refusal": 0, "full_refusal": 0},
    "supply":  {"single_point": 8, "multi_point": 5, "combo": 4, "cross_doc": 6,
                "scenario": 5, "scope_guard": 2, "partial_refusal": 0, "full_refusal": 0},
    "ops":     {"single_point": 6, "multi_point": 4, "combo": 2, "cross_doc": 3,
                "scenario": 5, "scope_guard": 0, "partial_refusal": 5, "full_refusal": 0},
    "honesty": {"single_point": 0, "multi_point": 0, "combo": 0, "cross_doc": 0,
                "scenario": 0, "scope_guard": 0, "partial_refusal": 5, "full_refusal": 10},
}
QTYPE_TOTAL = {"single_point": 38, "multi_point": 28, "combo": 24, "cross_doc": 21,
               "scenario": 20, "scope_guard": 11, "partial_refusal": 16, "full_refusal": 22}
STYLES = ["written", "colloquial", "elliptical"]
DIFFICULTIES = ["easy", "medium", "hard"]
EXPECTED_MODES = ["rag", "fallback", "either"]
REFUSAL_QTYPES = {"partial_refusal", "full_refusal"}

# source 归属的 9 个文档（用文件名关键词匹配）
DOCUMENTS = [
    "产品与规格手册",
    "产品知识_企业访谈补充",
    "餐饮服务食品安全操作规范_整理稿",
    "GB31654-2021",
    "GB31605-2020",
    "供应链与配送_企业访谈补充",
    "加盟与批发政策",
    "门店运营_企业访谈补充",
    "品牌矩阵与门店网络",
]
MIN_PER_DOC = 12
MIN_COLLOQUIAL_RATE = 0.30
MIN_INFORMAL_RATE = 0.38

# ── v3.1 修订合同（2026-10-14，两轮企业访谈后库内事实补全）──────────────
# 两题随库内事实补全改判（qtype 与 expected_mode 同步改，矩阵随之迁移）：
#   v3-p-023 会员价：full_refusal → scope_guard（库内§七明载"无会员储值体系"）
#   v3-pr-022 净菜：partial_refusal → scope_guard（26道名单+只供加盟商已入库）
MATRIX_V31 = {c: dict(v) for c, v in MATRIX.items()}
MATRIX_V31["price"]["scope_guard"] += 1
MATRIX_V31["price"]["full_refusal"] -= 1
MATRIX_V31["product"]["scope_guard"] += 1
MATRIX_V31["product"]["partial_refusal"] -= 1
QTYPE_TOTAL_V31 = dict(QTYPE_TOTAL)
QTYPE_TOTAL_V31["scope_guard"] += 2
QTYPE_TOTAL_V31["full_refusal"] -= 1
QTYPE_TOTAL_V31["partial_refusal"] -= 1
# 第 10 个文档：门店 SOP 填写版 2026-10-14 入库；v3.1 仅 1 题引用，
# 豁免 E7 每文档≥12 题的覆盖门禁（新增文档的覆盖扩充留给 v3.2）
DOCUMENTS_V31 = DOCUMENTS + ["门店SOP执行清单_填写版"]
NEW_DOC_E31_EXEMPT = {"门店SOP执行清单_填写版"}
VERSIONS = {
    "v3":    (MATRIX, QTYPE_TOTAL, DOCUMENTS, set()),
    "v3_1":  (MATRIX_V31, QTYPE_TOTAL_V31, DOCUMENTS_V31, NEW_DOC_E31_EXEMPT),
}

# 能力边界型题（如问实时库存）没有对应知识文档，允许使用这个受控来源标记。
# 仅用于拒答题，其他题型用它仍判 E5。
BOUNDARY_SOURCE = "（知识库边界·无对应文档）"

# 数字实体：小数（13.5）/ 整数度数、天数等（70℃、7天、5斤）；过滤纯编号噪声
_NUM_RE = re.compile(r"\d+(?:\.\d+)?")


def validate(data: list[dict], version: str = "v3"):
    matrix, qtype_total, documents, doc_exempt = VERSIONS[version]
    errors: list[str] = []
    warnings: list[str] = []

    def err(msg): errors.append(msg)
    def warn(msg): warnings.append(msg)

    # ── E1 总数 ──
    if len(data) != TOTAL:
        err(f"[E1] 总题数={len(data)}，应为 {TOTAL}")

    # ── 字段存在性 + 枚举（E4/E6）──
    cat_counter, matrix_actual = Counter(), {c: Counter() for c in CATEGORIES}
    style_counter, doc_counter = Counter(), Counter()
    ids, questions = set(), set()

    for i, x in enumerate(data, 1):
        tag = x.get("id") or f"第{i}条"
        q = (x.get("question") or "").strip()

        cat = x.get("category")
        if cat not in CAT_QUOTA:
            err(f"[E4] {tag} category 非法: {cat!r}")
        else:
            cat_counter[cat] += 1

        qt = x.get("qtype")
        if qt not in QTYPES:
            err(f"[E4] {tag} qtype 非法: {qt!r}")
        elif cat in CATEGORIES:
            matrix_actual[cat][qt] += 1

        if x.get("style") not in STYLES:
            err(f"[E4] {tag} style 非法: {x.get('style')!r}")
        else:
            style_counter[x["style"]] += 1

        if x.get("difficulty") not in DIFFICULTIES:
            err(f"[E4] {tag} difficulty 非法: {x.get('difficulty')!r}")
        if x.get("expected_mode") not in EXPECTED_MODES:
            err(f"[E4] {tag} expected_mode 非法: {x.get('expected_mode')!r}")

        # 拒答题的期望行为一致性
        if qt in REFUSAL_QTYPES and x.get("expected_mode") == "rag":
            err(f"[E4] {tag} qtype={qt} 但 expected_mode=rag（拒答题不应期望硬答）")

        # ── E5 source（跨文档题可命中多个文档，各计一次覆盖）──
        src = x.get("source", "")
        matched_docs = [d for d in documents if d in (src or "")]
        is_boundary = (src or "").strip().startswith(BOUNDARY_SOURCE[:6])
        if not src:
            err(f"[E5] {tag} source 为空")
        elif matched_docs:
            for d in matched_docs:
                doc_counter[d] += 1
        elif is_boundary and qt in REFUSAL_QTYPES:
            pass  # 拒答题允许受控的"知识库边界"来源，不计文档覆盖
        elif is_boundary:
            err(f"[E5] {tag} 边界来源标记仅可用于拒答题（partial/full_refusal），当前 qtype={qt}")
        else:
            err(f"[E5] {tag} source 不属于 {len(documents)} 个已知文档: {src[:40]!r}")

        # ── E6 key_facts ──
        kf = x.get("key_facts")
        if not isinstance(kf, list) or not (2 <= len(kf) <= 5):
            err(f"[E6] {tag} key_facts 应为长度2~5的数组，实际: "
                f"{type(kf).__name__}/{len(kf) if isinstance(kf, list) else '-'}")
        elif any(not str(f).strip() for f in kf):
            err(f"[E6] {tag} key_facts 含空条目")

        # ── E9 id / question 唯一 ──
        _id = x.get("id")
        if _id is None:
            err(f"[E9] {tag} 缺少 id")
        elif _id in ids:
            err(f"[E9] id 重复: {_id}")
        else:
            ids.add(_id)
        if not q:
            err(f"[E9] {tag} question 为空")
        elif q in questions:
            err(f"[E9] question 重复: {q[:30]}")
        else:
            questions.add(q)

        # ── W1 泄漏粗检：题面出现 GT/key_facts 里的数字（拒答题豁免，因其答案本应缺失）──
        if qt not in REFUSAL_QTYPES:
            answer_text = (x.get("ground_truth") or "") + " " + " ".join(map(str, kf or []))
            leaked = sorted({n for n in _NUM_RE.findall(answer_text)
                             if n in q and len(n) >= 2},
                            key=lambda s: (len(s), s), reverse=True)
            # 只报带单位上下文的强信号，避免把"一斤/几天"里的纯序号误报
            strong = [n for n in leaked
                      if re.search(re.escape(n) + r"\s*(?:\.\d)?\s*(?:元|度|℃|天|斤|个月|%|/斤|/只|/桶|/包|/箱)", answer_text)]
            if strong:
                warn(f"[W1] {tag} 题面疑似含答案数字 {strong[:3]}: {q[:30]}")

    # ── E2 category 配额 ──
    for c, quota in CAT_QUOTA.items():
        actual = cat_counter.get(c, 0)
        if actual != quota:
            err(f"[E2] 分组 {c}: 实际 {actual}，应为 {quota}（差 {actual - quota:+d}）")

    # ── E3 矩阵行列和 ──
    for c in CATEGORIES:
        for qt in QTYPES:
            want = matrix[c][qt]
            got = matrix_actual[c].get(qt, 0)
            if got != want:
                err(f"[E3] 矩阵[{c}][{qt}]: 实际 {got}，应为 {want}")
    for qt in QTYPES:
        got = sum(matrix_actual[c].get(qt, 0) for c in CATEGORIES)
        if got != qtype_total[qt]:
            err(f"[E3] 题型 {qt} 列和: 实际 {got}，应为 {qtype_total[qt]}")

    # ── E7 每文档 >=12（新版本文档入库晚，显式豁免者除外）──
    for doc in documents:
        n = doc_counter.get(doc, 0)
        if n < MIN_PER_DOC and doc not in doc_exempt:
            err(f"[E7] 文档覆盖不足 《{doc}》: {n} 题，至少 {MIN_PER_DOC}")

    # ── E8 风格占比 ──
    n = len(data) or 1
    colloq = style_counter.get("colloquial", 0)
    ellipt = style_counter.get("elliptical", 0)
    if colloq / n < MIN_COLLOQUIAL_RATE:
        err(f"[E8] colloquial 占比 {colloq}/{n}={colloq/n:.2%}，"
            f"应≥{MIN_COLLOQUIAL_RATE:.0%}")
    if (colloq + ellipt) / n < MIN_INFORMAL_RATE:
        err(f"[E8] colloquial+elliptical 占比 {(colloq+ellipt)}/{n}="
            f"{(colloq+ellipt)/n:.2%}，应≥{MIN_INFORMAL_RATE:.0%}")

    return errors, warnings, {
        "n": len(data), "categories": dict(cat_counter),
        "styles": dict(style_counter), "docs": dict(doc_counter),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", default="eval_questions_v3.json",
                    help="题库文件名（datasets/ 下）")
    ap.add_argument("--version", choices=list(VERSIONS), default="v3",
                    help="校验合同版本：v3 冻结矩阵 / v3_1 迁移矩阵+SOP文档")
    args = ap.parse_args()
    path = HERE / args.file
    if not path.exists():
        print(f"❌ 题库文件不存在: {path}")
        sys.exit(2)

    data = json.load(open(path, encoding="utf-8"))
    errors, warnings, stats = validate(data, args.version)

    print("=" * 64)
    print(f"评估集校验：{args.file}（合同版本 {args.version}）")
    print("=" * 64)
    print(f"总题数 {stats['n']}")
    print("分组分布:", {c: stats["categories"].get(c, 0) for c in CATEGORIES})
    print("风格分布:", {s: stats["styles"].get(s, 0) for s in STYLES})
    print("文档覆盖:")
    for d in VERSIONS[args.version][2]:
        tag = "（E7豁免）" if d in VERSIONS[args.version][3] else ""
        print(f"  {d:32s} {stats['docs'].get(d, 0):3d}{tag}")

    if warnings:
        print(f"\n⚠️  警告 {len(warnings)} 条（不阻断，需人工确认）:")
        for w in warnings:
            print("  " + w)
    if errors:
        print(f"\n❌ 错误 {len(errors)} 条:")
        for e in errors:
            print("  " + e)
        print(f"\n结果：不通过（{len(errors)} 错误，{len(warnings)} 警告）")
        sys.exit(1)

    print(f"\n✅ 全部硬性规则通过（{len(warnings)} 条警告待人工确认）")


if __name__ == "__main__":
    main()
