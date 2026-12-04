# -*- coding: utf-8 -*-
"""
FAQ 热路径阈值探针 / 标定助手（离线运行，不连 MySQL / Redis）

背景
----
线上链路 `backend/faq/bm25_search.py` 是：
    BM25 原始分 -> 全语料 softmax -> argmax 概率 -> 与 faq_bm25_threshold 比较
所以阈值的物理含义是「该 query 在全部候选 FAQ 中独占的概率质量占比」，
不是文本相似度。

三张词表（重要：职责必须分开）
------------------------------
  GUARD_SLOTS    校验/生产用的属性词典。要求尽可能全，因为上线后靠它拦住答非所问。
  PROBE_SLOTS    造困难负样本用的问法。刻意比 GUARD 更杂（含方言/口语），
                 用来压测 GUARD 的覆盖度 —— 认不出来的会进「盲区」，成为待补清单。
  VAR_TEMPLATES  正样本的口语改写模板（语义不变）。

如果 PROBE 和 GUARD 用同一批词，就会出现「按自己的规则造题、再自己认出来」的自证，
测出的效果是虚高的。本脚本因此刻意让 PROBE 覆盖超出 GUARD 的说法，
并输出「盲区率」与效果的乐观/悲观区间，而不是一个单点数字。

样本构成
--------
  SELF      库内原始问题                               期望命中
  POS_VAR   库内问题的口语改写                         期望命中
  HARD_NEG  同主体 + 换一个库内没有答案的属性问法      期望转 RAG
  EASY_NEG  通用知识 query（分类器训练集）             期望转 RAG（仅洞察，不计入约束）

为什么不把 EASY_NEG 计入约束：线上通用问题会先被 BERT 分类器拦下走直答，
根本到不了 FAQ 通道，用它反推阈值会得出「无解」的错误结论。

用法
----
python scripts/evaluation/calibration/calibrate_faq_threshold.py
python scripts/evaluation/calibration/calibrate_faq_threshold.py --dump logs/faq_threshold_samples.csv
"""

import argparse
import csv
import json
import os
import sys

import numpy as np
from rank_bm25 import BM25Okapi

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)

# 必须复用线上同一分词口径，否则 softmax 分布不可比、标定结果无效
from backend.faq.preprocess import preprocess_text  # noqa: E402


# ── 表 1：校验词典（生产用，要求尽可能全）──────────────────────────────
GUARD_SLOTS = [
    ("价格", ["多少钱", "多少一斤", "多少钱一斤", "多少钱一包", "多少钱一份",
             "价格", "价位", "贵不贵", "贵吗", "几块钱", "什么价", "多少钱一盒",
             "售价", "定价", "报价", "收费", "批发价", "零售价", "怎么卖",
             "啥价", "好多钱", "咋卖"]),
    ("保质期", ["保质期", "保质", "过期", "能放多久", "可以放多久", "放多久", "多久过期",
               "有效期", "什么时候过期", "到期", "生产日期", "能保存多久", "能放几天",
               "能搁多久", "过期没", "放多久不会坏"]),
    ("储存", ["保存", "储存", "存放", "常温", "冷藏", "冷冻", "放冰箱", "怎么放",
             "要不要冷冻", "需要冷藏", "常温还是冷藏"]),
    ("新鲜度", ["新鲜", "变质", "坏了", "坏了吗", "馊", "酸了", "放坏了", "坏没坏",
               "酸了怎么办", "咋看坏没坏"]),
    ("食用方法", ["怎么吃", "加热", "即食", "食用方法", "吃法", "可以吃吗",
                 "可以直接吃", "要不要热", "需要加热", "微波炉", "咋吃", "用不用热"]),
]

# ── 表 2：造题句型（含方言口语，刻意超出 GUARD，用于暴露盲区）───────────
PROBE_SLOTS = [
    ("价格", ["多少钱", "多少钱一斤", "几块钱", "贵不贵", "啥价", "怎么卖",
             "售价是多少", "好多钱", "咋卖"]),
    ("保质期", ["保质期多久", "能放多久", "什么时候过期", "过期没",
               "放多久不会坏", "能搁多久"]),
    ("储存", ["怎么保存", "要放冰箱吗", "常温还是冷藏", "要不要冷冻",
             "咋存放", "放常温下行吗"]),
    ("新鲜度", ["新鲜吗", "放坏了还能吃吗", "坏了吗", "酸了怎么办", "咋看坏没坏"]),
    ("食用方法", ["怎么吃", "要加热吗", "可以直接吃吗", "咋吃", "用不用热"]),
]

# 主体里若残留这些疑问成分，拼出来的变体会是病句
QUESTION_WORDS = ["怎么", "如何", "什么", "为什么", "哪些", "是不是", "能否", "怎样"]

# ── 表 3：正样本的口语改写模板（语义必须不变）──────────────────────────
VAR_TEMPLATES = ["{c}？", "{c}", "请问{c}", "{c}？麻烦说下", "想问一下{c}", "{c}呢"]


def slot_of_guard(text):
    """用 GUARD 词典识别文本属于哪些属性槽位（生产校验口径）。"""
    return set(name for name, kws in GUARD_SLOTS if any(k in text for k in kws))


def _extract_subject_and_slot(q):
    """
    只在问句是「主体 + 属性问法」的干净结构时返回 (主体, 原属槽位)，否则 None。
    原句若残留疑问词，拼出的变体会是病句，会污染统计 —— 宁可样本少，不要样本脏。
    """
    core = q.rstrip("？?。. ")
    for name, kws in GUARD_SLOTS:
        for kw in sorted(kws, key=len, reverse=True):
            if kw in core:
                rest = core.replace(kw, "")
                if any(w in rest for w in QUESTION_WORDS):
                    return None
                rest = rest.strip("的了吗呢吧 ，,、")
                if len(rest) < 2:
                    return None
                return rest, name
    return None


def build_samples(faq_rows):
    samples = []
    for _cat, q, _a in faq_rows:
        core = q.rstrip("？?。. ")
        samples.append({"text": core, "group": "SELF", "expect": "hit", "src": q, "probe": ""})

        for tpl in VAR_TEMPLATES:
            t = tpl.format(c=core)
            if t and t != core:
                samples.append({"text": t, "group": "POS_VAR", "expect": "hit",
                                "src": q, "probe": tpl})

        got = _extract_subject_and_slot(q)
        if not got:
            continue
        subject, own_slot = got
        for name, probes in PROBE_SLOTS:
            if name == own_slot:
                continue
            # 库里若已有「该主体 + 该属性」的问答，那是跨意图正样本，不能当负样本
            guard_kws = dict(GUARD_SLOTS)[name]
            if any(subject in r[1] and any(k in r[1] for k in guard_kws) for r in faq_rows):
                continue
            for p in probes:
                samples.append({"text": f"{subject}{p}？", "group": "HARD_NEG",
                                "expect": "rag", "src": q, "probe": p})
    return samples


def load_easy_negatives(path):
    if not os.path.exists(path):
        return []
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            if d.get("label") == "通用知识":
                out.append({"text": d["query"], "group": "EASY_NEG",
                            "expect": "rag", "src": "", "probe": ""})
    return out


def pct(a, p):
    return float(np.percentile(a, p)) if len(a) else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--faq", default=os.path.join(ROOT, "data", "faq", "deli_faq.csv"))
    ap.add_argument("--classifier-data",
                    default=os.path.join(ROOT, "bert_training", "deli_classifier.json"))
    ap.add_argument("--current", type=float, default=0.85, help="线上当前阈值")
    ap.add_argument("--dump", default=None, help="导出逐条样本明细 csv 供人工复核")
    ap.add_argument("--no-easy", action="store_true")
    args = ap.parse_args()

    with open(args.faq, encoding="utf-8-sig") as f:
        faq_rows = [(r[0], r[1], r[2]) for r in csv.reader(f) if len(r) > 2][1:]
    if not faq_rows:
        print("FAQ 语料为空，检查路径：", args.faq)
        return 1
    corpus = [q for _c, q, _a in faq_rows]
    bm25 = BM25Okapi([preprocess_text(q) for q in corpus])
    print(f"FAQ 语料 {len(corpus)} 条，随机基线 = 1/{len(corpus)} = {1 / len(corpus):.4f}\n")

    def score(q):
        s = bm25.get_scores(preprocess_text(q))
        e = np.exp(s - np.max(s))
        p = e / np.sum(e)
        i = int(p.argmax())
        return float(p[i]), corpus[i], faq_rows[i][2]

    samples = build_samples(faq_rows)
    if not args.no_easy:
        samples += load_easy_negatives(args.classifier_data)
    for s in samples:
        s["score"], s["top1_q"], s["top1_a"] = score(s["text"])
        s["qs"] = slot_of_guard(s["text"])
        s["hs"] = slot_of_guard(s["top1_q"])

    if args.dump:
        os.makedirs(os.path.dirname(args.dump), exist_ok=True)
        with open(args.dump, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f)
            w.writerow(["group", "expect", "text", "score", "top1_question",
                        "query_slots", "hit_slots", "probe", "src"])
            for s in samples:
                w.writerow([s["group"], s["expect"], s["text"], round(s["score"], 4),
                            s["top1_q"], "|".join(sorted(s["qs"])), "|".join(sorted(s["hs"])),
                            s["probe"], s["src"]])
        print(f"明细已导出：{args.dump}\n")

    print("── 分数分布 ──")
    print(f"{'组':<10}{'n':>6}{'min':>9}{'p10':>9}{'p50':>9}{'p90':>9}{'max':>9}")
    for grp in ("SELF", "POS_VAR", "HARD_NEG", "EASY_NEG"):
        g = [s["score"] for s in samples if s["group"] == grp]
        if not g:
            continue
        print(f"{grp:<10}{len(g):>6}{min(g):>9.3f}{pct(g,10):>9.3f}"
              f"{pct(g,50):>9.3f}{pct(g,90):>9.3f}{max(g):>9.3f}")

    hard = [s for s in samples if s["group"] == "HARD_NEG"]
    pos = [s for s in samples if s["group"] in ("SELF", "POS_VAR")]

    print(f"\n── 当前阈值 {args.current}（无校验）──")
    for grp in ("SELF", "POS_VAR"):
        g = [s for s in samples if s["group"] == grp]
        hit = sum(1 for s in g if s["score"] >= args.current)
        print(f"  {grp:<9} 命中 {hit}/{len(g)} ({hit / len(g):.1%})")
    fn = sum(1 for s in hard if s["score"] >= args.current)
    print(f"  HARD_NEG 误放行 {fn}/{len(hard)} ({fn / len(hard):.1%})")

    print("\n── 阈值-权衡曲线（无校验）──")
    print(f"{'阈值':<8}{'正样本召回':>12}{'困难负样本误放行':>20}")
    for t in [0.50, 0.70, 0.80, 0.85, 0.90, 0.95, 0.99]:
        rec = sum(1 for s in pos if s["score"] >= t) / max(len(pos), 1)
        fpr = sum(1 for s in hard if s["score"] >= t) / max(len(hard), 1)
        print(f"{t:<8.2f}{rec:>11.1%}{fpr:>19.1%}"
              f"{'   <- 当前' if abs(t - args.current) < 1e-9 else ''}")

    # ── 槽位校验效果：给区间，不给单点 ──────────────────────────────
    def guard_passes(s, assume_blind_recognized):
        """
        生产语义：只有「双方都能认出槽位、且无交集」才拦下；任一方认不出就放行（保守）。

        assume_blind_recognized=True 是乐观上界 —— 假装盲区也能被正确识别，此时
        盲区样本按其真实相异的属性被拦下，误放行最低，但正样本里的盲区也会被误拦、召回下降。
        默认实现走 False（即盲区放行），这也是生产上应有的保守行为。
        """
        if not s["qs"]:
            return not assume_blind_recognized  # 盲区：乐观拦下 / 悲观放行
        if not s["hs"]:
            return True                         # 命中侧认不出，无从比较，放行
        return bool(s["qs"] & s["hs"])

    blind = [s for s in hard if not s["qs"]]
    print("\n── 加属性槽位一致性校验的效果 ──")
    print("  生产语义：双方槽位都能认出且无交集才拦下；任一方认不出就放行（保守）。")
    print(f"  校验盲区：困难负样本里属性词没被词典认出来的 {len(blind)}/{len(hard)} "
          f"({len(blind) / max(len(hard), 1):.1%}) —— 这些会漏网。")
    if blind:
        print(f"  待补入 GUARD 词典的说法：{', '.join(sorted({s['probe'] for s in blind})[:12])}")

    print(f"\n{'口径（盲区一律放行）':<28}{'正样本召回':>12}{'困难负样本误放行':>20}")
    for t in (0.70, 0.80, 0.85, 0.90):
        rec = sum(1 for s in pos if s["score"] >= t and guard_passes(s, False)) / max(len(pos), 1)
        fpr = sum(1 for s in hard if s["score"] >= t and guard_passes(s, False)) / max(len(hard), 1)
        mark = "   <- 当前阈值" if abs(t - args.current) < 1e-9 else ""
        print(f"{f'阈值 {t} + 校验':<28}{rec:>11.1%}{fpr:>19.1%}{mark}")
    print("  注：补全词典能再降误放行，但原本放行的盲区正样本也可能被误拦，需补完重跑。")

    lost = [s for s in pos if s["score"] >= args.current and not guard_passes(s, False)]
    if lost:
        print(f"  校验误拦的正样本（净损失）{len(lost)}/{len(pos)} "
              f"({len(lost) / max(len(pos),1):.1%})：")
        for s in lost[:5]:
            print(f"    「{s['text']}」-> {s['top1_q']}  "
                  f"q={sorted(s['qs'])} vs hit={sorted(s['hs'])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
