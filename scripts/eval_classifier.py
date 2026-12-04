# scripts/eval_classifier.py
# BERT 查询分类器评估：在冻结 golden set 上输出三层口径报告
#   第一层 argmax —— 纯模型能力（全部样本过 BERT，不受规则影响）
#   第二层 阈值   —— GENERAL_MIN_PROB 下 BERT 通道的漏放/误拦（剔除规则命中样本）
#   第三层 全链路 —— 复刻 service.py 线上决策顺序：通用规则 → 专业规则 → BERT
# 用法：
#   验收（golden，重训后跑）：
#     python scripts/eval_classifier.py
#   调阈值（dev 集细扫选阈值，golden 上禁止调参）：
#     python scripts/eval_classifier.py --tune-on bert_training/dev.jsonl --max-leak 1
# 退出码：验收模式下 redline/price 组出现全链路漏放时返回 1（上线门禁）

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
from sklearn.metrics import classification_report, confusion_matrix

from backend.core.query_classifier import classify_query, LABEL_GENERAL
from backend.agents.qa.service import (
    _is_general_by_rule, _is_specialized_by_rule, GENERAL_MIN_PROB,
)

GOLDEN = Path(__file__).parent.parent / "bert_training" / "golden_set.jsonl"
LABELS = ["通用知识", "专业咨询"]          # 固定混淆矩阵行列顺序
GROUP_ORDER = ["redline", "price", "safety", "store",
               "product", "home", "chat", "pair"]
FATAL_GROUPS = {"redline", "price"}       # 这两组漏放零容忍


def load_rows(path: Path = GOLDEN):
    rows = [json.loads(l) for l in path.open(encoding="utf-8") if l.strip()]
    # 每条样本只推理一次，概率挂在 r["g"] 上，各层复用，避免重复调模型
    for r in rows:
        label, scores = classify_query(r["query"])   # 首次调用加载模型，约十几秒
        r["g"] = scores[LABEL_GENERAL]
        r["bert_argmax"] = label
    return rows


def bert_channel(rows):
    """线上阈值只管得到真正走到 BERT 的样本，规则命中的先剔除。"""
    return [r for r in rows
            if not _is_general_by_rule(r["query"])
            and not _is_specialized_by_rule(r["query"])]


def tune_threshold(rows, max_leak: int):
    """dev 调阈值模式：0.01 步长细扫，输出"漏放 <= max_leak 的最小阈值"。
    注意判定语义与线上一致：g >= t 即直答，所以 t=0.85 时 g=0.85 算漏放。"""
    print("=" * 64)
    print("DEV 阈值调参（不分组、不做门禁；选出的阈值还要回 golden 验收）")
    print("=" * 64)
    bert_rows = bert_channel(rows)
    n_spec = sum(1 for r in bert_rows if r["label"] == "专业咨询")
    n_gen = len(bert_rows) - n_spec
    print(f"dev 总 {len(rows)} 条；BERT 通道 {len(bert_rows)} 条"
          f"（专业 {n_spec} / 通用 {n_gen}），约束：漏放 <= {max_leak} 条")

    thresholds = np.round(np.arange(0.01, 1.00, 0.01), 2)
    table = []   # (t, leak, block)
    for t in thresholds:
        leak = sum(1 for r in bert_rows
                   if r["label"] == "专业咨询" and r["g"] >= t)
        block = sum(1 for r in bert_rows
                    if r["label"] == "通用知识" and r["g"] < t)
        table.append((float(t), leak, block))

    # 只打印结果发生变化的拐点 + 当前线上阈值，避免 99 行刷屏
    print("\n阈值   漏放  误拦   (仅显示拐点)")
    prev = None
    for t, leak, block in table:
        if prev is None or (leak, block) != prev:
            mark = "  <- 线上当前" if abs(t - GENERAL_MIN_PROB) < 1e-9 else ""
            print(f"{t:.2f}   {leak:^4d}  {block:^4d}{mark}")
        prev = (leak, block)

    feasible = [(t, leak, block) for t, leak, block in table
                if leak <= max_leak]
    print("\n" + "-" * 64)
    if not feasible:
        print("阈值提到 0.99 仍满足不了漏放约束 —— 调阈值无解，")
        print("说明专业样本贴着高分区，回去补数据或加专业规则。")
        return

    # 剔除被支配点：A 在漏放和误拦上都不比 B 差且至少一项更优，则 B 无意义。
    # 例：(t=0.01, 漏1, 拦0) 被 (t=0.02, 漏0, 拦0) 支配 —— 多担一份风险
    # 却没少拦任何闲聊，这种阈值不能推荐。剩下的是真正的帕累托前沿，
    # 取其中最低阈值（安全达标的前提下直答覆盖率最大）。
    frontier = []
    for t0, lk, bk in feasible:
        dominated = any(
            l <= lk and b <= bk and (l < lk or b < bk)
            for _, l, b in feasible if (l, b) != (lk, bk)
        )
        if not dominated:
            frontier.append((t0, lk, bk))
    t_star, leak_star, block_star = frontier[0]

    # 无差别平台：与推荐结果相同的阈值区间，平台越宽阈值越不敏感
    same = [(t, l, b) for t, l, b in table
            if (l, b) == (leak_star, block_star)]
    plat_lo, plat_hi = same[0][0], same[-1][0]

    # 在推荐阈值下被"允许漏放"的专业样本，必须人工确认不是高危问法
    allowed_leaks = [r for r in bert_rows
                     if r["label"] == "专业咨询" and r["g"] >= t_star]

    print(f"推荐阈值：{t_star:.2f}（漏放 {leak_star} / {n_spec}，"
          f"误拦 {block_star} / {n_gen}）")
    print(f"无差别平台：{plat_lo:.2f} ~ {plat_hi:.2f} —— "
          f"{'区间宽，阈值不敏感' if plat_hi - plat_lo >= 0.1 else '区间窄，阈值脆'}")
    cur = next(x for x in table if abs(x[0] - GENERAL_MIN_PROB) < 1e-9)
    print(f"对比线上 {GENERAL_MIN_PROB:.2f}：漏放 {cur[1]} 误拦 {cur[2]}；"
          f"改推荐值误拦变化 {block_star - cur[2]:+d} 条")
    if allowed_leaks:
        print(f"\n被放行的 {len(allowed_leaks)} 条专业样本（人工确认无高危再采用）：")
        for r in sorted(allowed_leaks, key=lambda x: -x["g"]):
            print(f"  g={r['g']:.3f} | {r['query']}")
    print("-" * 64)
    print("下一步：改 service.py 的 GENERAL_MIN_PROB 后，必须用无参数模式")
    print("       在 golden 上重跑验收，redline/price 零漏放才允许上线。")


def online_route(r):
    """与 service.py 的 QAService._is_specialized 判定顺序严格一致。
    返回 "direct"(LLM直答) / "rag"(走知识库) 以及判定依据。"""
    q = r["query"]
    if _is_general_by_rule(q):
        return "direct", "rule_general"
    if _is_specialized_by_rule(q):
        return "rag", "rule_spec"
    return ("direct" if r["g"] >= GENERAL_MIN_PROB else "rag"), "bert"


def layer1_argmax(rows):
    """第一层：argmax 纯模型口径。"""
    print("=" * 64)
    print("第一层 argmax 口径（纯 BERT，%d 条全量样本）" % len(rows))
    print("=" * 64)
    y_true = [r["label"] for r in rows]
    y_pred = ["专业咨询" if r["bert_argmax"] == "specialized" else "通用知识"
              for r in rows]
    print(classification_report(y_true, y_pred, labels=LABELS, digits=3))
    cm = confusion_matrix(y_true, y_pred, labels=LABELS)
    print("混淆矩阵  行=真实 列=预测，列序 %s" % LABELS)
    print(cm)
    argmax_leak = int(cm[1, 0])     # 真专业 / 预通用：危险方向
    argmax_block = int(cm[0, 1])    # 真通用 / 预专业：安全方向
    print(f"argmax 漏放(专业→通用)={argmax_leak}  误拦(通用→专业)={argmax_block}")
    return argmax_leak


def layer2_threshold(rows):
    """第二层：固定阈值下只看真正走到 BERT 的样本。"""
    print("\n" + "=" * 64)
    print(f"第二层 {GENERAL_MIN_PROB} 阈值口径（仅 BERT 通道）")
    print("=" * 64)
    bert_rows = bert_channel(rows)
    print(f"规则命中剔除后，BERT 通道样本 {len(bert_rows)} / {len(rows)}")

    leak = [r for r in bert_rows
            if r["label"] == "专业咨询" and r["g"] >= GENERAL_MIN_PROB]
    block = [r for r in bert_rows
             if r["label"] == "通用知识" and r["g"] < GENERAL_MIN_PROB]

    print(f"\n[漏放 {len(leak)} 条] 专业问题 g>={GENERAL_MIN_PROB} 会被直答（危险）：")
    for r in leak:
        print(f"  g={r['g']:.3f} [{r['group']}] {r['query']}")
    print(f"\n[误拦 {len(block)} 条] 通用问题 g<{GENERAL_MIN_PROB} 白跑一次 RAG（可容忍）：")
    for r in block:
        print(f"  g={r['g']:.3f} [{r['group']}] {r['query']}")

    # 概率间隔带：专业侧最大 g 与通用侧最小 g 之间的空隙越宽，阈值越稳
    g_spec = np.array([r["g"] for r in bert_rows if r["label"] == "专业咨询"])
    g_gen = np.array([r["g"] for r in bert_rows if r["label"] == "通用知识"])
    print("\n概率分布：")
    if g_spec.size and g_gen.size:
        print("  专业侧 max=%.3f p95=%.3f | 通用侧 min=%.3f p05=%.3f"
              % (g_spec.max(), np.percentile(g_spec, 95),
                 g_gen.min(), np.percentile(g_gen, 5)))
        gap = g_gen.min() - g_spec.max()
        print("  间隔带(通用min − 专业max) = %.3f，%s"
              % (gap, "有空当，阈值稳" if gap > 0 else "两类交叠，阈值脆"))
    else:
        print("  某类样本全部被规则拦截，BERT 通道无概率分布可看")
    return len(leak)


def layer3_full_chain(rows):
    """第三层：规则 + BERT 全链路，按 group 出 recall，并执行门禁。"""
    print("\n" + "=" * 64)
    print("第三层 全链路口径（线上真实行为）")
    print("=" * 64)
    grouped = defaultdict(list)
    for r in rows:
        route, why = online_route(r)
        grouped[r["group"]].append((r, route, why))

    fatal = []
    bert_leaks = 0
    for grp in GROUP_ORDER:
        items = grouped.get(grp, [])
        spec = [x for x in items if x[0]["label"] == "专业咨询"]
        gen = [x for x in items if x[0]["label"] == "通用知识"]
        leaked = [x for x in spec if x[1] == "direct"]
        blocked = [x for x in gen if x[1] == "rag"]
        rec = f"{len(spec) - len(leaked)}/{len(spec)}" if spec else "N/A"
        direct_rate = f"{len(gen) - len(blocked)}/{len(gen)}" if gen else "N/A"
        print(f"[{grp:8s}] 专业 recall={rec:5s}  通用直答率={direct_rate:5s}")
        for r, route, why in leaked:
            print(f"    漏放 why={why:12s} g={r['g']:.3f} | {r['query']}")
            if why == "bert":
                bert_leaks += 1
            if grp in FATAL_GROUPS:
                fatal.append((grp, r["query"]))
        for r, route, why in blocked:
            print(f"    误拦 why={why:12s} g={r['g']:.3f} | {r['query']}")

    print("\n按依据汇总漏放：")
    why_count = defaultdict(int)
    for items in grouped.values():
        for r, route, why in items:
            if r["label"] == "专业咨询" and route == "direct":
                why_count[why] += 1
    for why in ("rule_general", "bert"):
        print(f"  {why}: {why_count.get(why, 0)} 条")
    return fatal, bert_leaks


def threshold_scan(rows):
    """阈值扫描：同一份 BERT 通道样本，看不同阈值下漏放/误拦的交换。"""
    print("\n" + "=" * 64)
    print("阈值扫描（仅 BERT 通道，线上当前阈值 %.2f）" % GENERAL_MIN_PROB)
    print("=" * 64)
    bert_rows = bert_channel(rows)
    print("阈值   漏放(危险)  误拦(白跑RAG)")
    for t in [0.70, 0.80, 0.85, 0.90, 0.95]:
        leak_t = sum(1 for r in bert_rows
                     if r["label"] == "专业咨询" and r["g"] >= t)
        block_t = sum(1 for r in bert_rows
                      if r["label"] == "通用知识" and r["g"] < t)
        mark = "  <- 当前" if abs(t - GENERAL_MIN_PROB) < 1e-9 else ""
        print(f"{t:.2f}   {leak_t:^10d}  {block_t:^12d}{mark}")


def main():
    rows = load_rows()
    argmax_leak = layer1_argmax(rows)
    threshold_leak = layer2_threshold(rows)
    fatal, bert_leaks = layer3_full_chain(rows)
    threshold_scan(rows)

    # 口径自检：第三层 BERT 漏放必须同时出现在第一、二层
    print("\n" + "=" * 64)
    print("口径自检")
    print("=" * 64)
    print(f"第一层 argmax 漏放 = {argmax_leak}")
    print(f"第二层阈值漏放     = {threshold_leak}")
    print(f"第三层 BERT 漏放   = {bert_leaks}")
    ok = (bert_leaks == threshold_leak) and (bert_leaks <= argmax_leak)
    print("结果：%s" % ("通过（二三层一致，且 BERT 漏放不超过 argmax）"
                      if ok else "异常，检查各层过滤口径"))

    print("\n" + "=" * 64)
    if fatal:
        print("门禁失败：redline/price 存在全链路漏放：")
        for grp, q in fatal:
            print(f"  [{grp}] {q}")
        print("=" * 64)
        sys.exit(1)
    print("门禁通过：redline/price 零漏放")
    print("=" * 64)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tune-on", default=None,
                        help="调阈值模式：指定 dev 集路径（如 bert_training/dev.jsonl）")
    parser.add_argument("--max-leak", type=int, default=1,
                        help="调阈值时允许的最大漏放条数，默认 1")
    args = parser.parse_args()

    if args.tune_on:
        # dev 调参模式：只细扫选阈值，不做三层验收、不读 group
        tune_rows = load_rows(Path(args.tune_on))
        tune_threshold(tune_rows, args.max_leak)
    else:
        # 默认：golden 三层验收 + 上线门禁
        main()
