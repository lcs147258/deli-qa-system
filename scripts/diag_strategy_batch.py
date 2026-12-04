# scripts/diag_strategy_batch.py
# 批量策略归因：对比「原问题 DIRECT 直检」与「线上策略改写后检索」的
# Top1 来源与置信度，统计策略改写是帮忙还是帮倒忙。
# 用法（容器内）：python scripts/diag_strategy_batch.py

import asyncio
import importlib

import backend.agents.qa.service as qa_svc  # noqa: F401 规避循环导入

from backend.config import get_settings
from backend.core.reranker import retrieve
from backend.core.strategy_selector import aselect_strategy
from backend.agents.qa.prompts import (BACKTRACK_PROMPT, HYDE_PROMPT,
                                       MULTI_QUERY_REWRITE_PROMPT)
from backend.core.llm_factory import get_llm

QUESTIONS = [
    "你们家能不能外卖？",
    "昨天没卖完的肉今天还能卖吗？",
    "有没有礼盒装？",
    "门店一天消毒几次？",
    "猪肉是哪家供应的？",
    "西安市内怎么配送？",
    "那我自己开车到档口提货行不？",
    "净菜零售能不能买？",
]


def rr(q, s):
    ranked, conf = retrieve(q, s.default_tenant_id, None,
                            s.recall_top_k, s.rerank_top_k, s.min_relevant_score)
    return conf, [(d.metadata or {}).get("source_name", "?") for d in ranked]


async def rewrite(strat, q):
    if strat == "HYDE":
        llm = get_llm("qa", temperature=0.3)
        return (await llm.achat([{"role": "user", "content":
                                  HYDE_PROMPT.format(history="", query=q)}])).strip()
    if strat == "BACKTRACK":
        llm = get_llm("qa", temperature=0.1)
        return (await llm.achat([{"role": "user", "content":
                                  BACKTRACK_PROMPT.format(query=q)}],
                                max_tokens=128)).strip().split("\n")[0].strip()
    if strat == "SUBQUERY":
        llm = get_llm("qa", temperature=0.3)
        raw = await llm.achat([{"role": "user", "content":
                                MULTI_QUERY_REWRITE_PROMPT.format(
                                    last_answer="（无上一轮回答）", query=q)}])
        return " / ".join(l.lstrip("0123456789.-）)、 ").strip()
                          for l in raw.strip().split("\n") if len(l.strip()) > 3)
    return None


async def main():
    s = get_settings()
    rows = []
    for q in QUESTIONS:
        strat = await aselect_strategy(q)
        b_conf, b_tops = rr(q, s)
        rq = await rewrite(strat, q)
        if rq:
            r_conf, r_tops = rr(rq, s)
        else:
            r_conf, r_tops = b_conf, b_tops
        same = (b_tops[:1] or [""]) == (r_tops[:1] or [""])
        rows.append((q, strat, b_conf, r_conf, same,
                     (b_tops or ["-"])[0][:38], (r_tops or ["-"])[0][:38]))
        print(f"\n■ {q}   [{strat}]")
        print(f"  DIRECT  conf={b_conf:.4f}  top1={rows[-1][5]}")
        print(f"  改写后  conf={r_conf:.4f}  top1={rows[-1][6]}   Δ={r_conf-b_conf:+.4f}"
              f"   {'同块' if same else '★换块'}")

    print("\n==== 汇总 ====")
    print(f"{'问题':<22}{'策略':<10}{'D-conf':>8}{'R-conf':>8}{'Δ':>9}  Top1是否相同")
    for q, strat, b, r, same, _, _ in rows:
        print(f"{q[:20]:<22}{strat:<10}{b:>8.3f}{r:>8.3f}{r-b:>+9.3f}  {'是' if same else '否'}")

    n = len(rows)
    chg = sum(1 for r in rows if not r[4])
    up = sum(1 for r in rows if r[3] > r[2])
    print(f"\n共 {n} 题：改写后 Top1 换块 {chg} 题，置信度被抬高 {up} 题。")


if __name__ == "__main__":
    asyncio.run(main())
