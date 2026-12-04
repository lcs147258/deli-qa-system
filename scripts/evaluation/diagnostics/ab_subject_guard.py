# -*- coding: utf-8 -*-
"""
主体一致性校验（第五道闸门）的同进程 A/B。

为什么单独写这个脚本
--------------------
verify_faq_cascade.py 比较的是「BM25+槽位」与「+embedding 复核」两档，
没法隔离出「属性槽位校验」里新增的**主体（品类）校验**单独的贡献：
它只能加拦截，召回理论上只会降不会升，所以需要同进程、同语料、同样本，
只把 consistent() 换成"只有属性槽位、不含主体校验"的旧版本做对照。

用法（容器内，配置走 .env.docker）
--------------------------------
docker exec edurag-web python scripts/evaluation/diagnostics/ab_subject_guard.py
"""

import csv
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts", "evaluation", "calibration"))

FAQ_CSV = os.path.join(ROOT, "data", "faq", "deli_faq.csv")


def build_queries():
    from calibrate_faq_threshold import build_samples
    with open(FAQ_CSV, encoding="utf-8-sig") as f:
        rows = [r for r in csv.reader(f) if len(r) > 2][1:]
    samples = build_samples([(r[0], r[1], r[2]) for r in rows])
    pos = list(dict.fromkeys(s["text"] for s in samples
                             if s["group"] in ("SELF", "POS_VAR")))
    hard = list(dict.fromkeys(s["text"] for s in samples
                              if s["group"] == "HARD_NEG"))
    return pos, hard


def run(bm, queries):
    return sum(1 for q in queries if not bm.search(q)[1])


def main():
    from backend.config import get_settings
    import backend.faq.bm25_search as bs
    from backend.faq.mysql_client import MySQLClient
    from backend.faq.redis_client import RedisClient
    from backend.faq import slot_guard

    s = get_settings()
    print(f"配置：threshold={s.faq_bm25_threshold} slot_guard={s.faq_slot_guard}")

    redis_c, mysql_c = RedisClient(), MySQLClient()
    bm = bs.BM25Search(redis_c, mysql_c)
    if not bm.available:
        print("FAQ 通道不可用")
        return
    redis_c.get_answer = lambda _q: None
    redis_c.set_data = lambda *_a, **_k: None
    bm.emb_confirm = False  # 只比第一道（BM25 + 槽位/主体校验）

    print(f"语料：{len(bm.original_questions)} 条（来自 MySQL）")
    pos, hard = build_queries()
    print(f"样本：正样本 {len(pos)} / 困难负样本 {len(hard)}\n")

    # ── A：旧版 consistent（只有属性槽位）──
    def old_consistent(query, hit_question):
        q_slots, h_slots = slot_guard.slots_of(query), slot_guard.slots_of(hit_question)
        if not q_slots or not h_slots:
            return True
        return bool(q_slots & h_slots)

    bs.slot_consistent = old_consistent
    pos_a, hard_a = run(bm, pos), run(bm, hard)

    # ── B：现网 consistent（属性槽位 + 主体校验）──
    bs.slot_consistent = slot_guard.consistent
    pos_b, hard_b = run(bm, pos), run(bm, hard)

    print(f"{'':<22}{'正样本召回':>14}{'困难负样本误放行':>20}")
    print(f"{'A 旧（仅属性槽位）':<20}{pos_a}/{len(pos)} ({pos_a/len(pos):.1%})"
          f"{hard_a}/{len(hard)} ({hard_a/len(hard):.1%})")
    print(f"{'B 新（+主体校验）':<20}{pos_b}/{len(pos)} ({pos_b/len(pos):.1%})"
          f"{hard_b}/{len(hard)} ({hard_b/len(hard):.1%})")
    print(f"\n净变化：召回 {pos_b - pos_a:+d} 条 ({(pos_b-pos_a)/len(pos):+.1%})，"
          f"误放行 {hard_b - hard_a:+d} 条 ({(hard_b-hard_a)/len(hard):+.1%})")

    # ── 被主体校验新增拦下的正样本（= 误拦清单，必须人工确认是否真的答错）──
    lost = []
    bs.slot_consistent = old_consistent
    for q in pos:
        if not bm.search(q)[1]:
            lost.append(q)
    bs.slot_consistent = slot_guard.consistent
    blocked = [q for q in lost if bm.search(q)[1]]
    print(f"\n主体校验新增拦下的正样本 {len(blocked)} 条（这就是误拦代价）：")
    for q in blocked[:30]:
        print("   -", q)


if __name__ == "__main__":
    main()
