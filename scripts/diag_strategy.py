# scripts/diag_strategy.py
# 策略归因：对同一问题对比「原始 query 直检」与「线上实际策略改写后检索」
# 的最终置信度与 Top1 来源，判断策略是在帮忙还是帮倒忙。
# 用法（容器内）：python scripts/diag_strategy.py "问题文本"

import asyncio
import sys

import backend.agents.qa.service  # noqa: F401 先于 strategy_selector 导入，规避循环导入

from backend.config import get_settings
from backend.core.reranker import retrieve
from backend.core.strategy_selector import aselect_strategy


def run_retrieve(q, s):
    ranked, conf = retrieve(q, s.default_tenant_id, None,
                            s.recall_top_k, s.rerank_top_k, s.min_relevant_score)
    tops = [(d.metadata or {}).get("source_name", "?")[:60] for d in ranked]
    return conf, tops


async def main():
    q = sys.argv[1]
    s = get_settings()

    strat = await aselect_strategy(q)
    print(f"QUERY : {q}")
    print(f"策略   : {strat}")

    base_conf, base_tops = run_retrieve(q, s)
    print(f"\n[DIRECT 原问题直检] conf={base_conf:.4f}")
    for i, t in enumerate(base_tops, 1):
        print(f"   {i}. {t}")

    if strat == "HYDE":
        from backend.agents.qa.service import HYDE_PROMPT
        from backend.core.llm_factory import get_llm
        llm = get_llm("qa", temperature=0.3)
        rq = (await llm.achat([{"role": "user",
                                "content": HYDE_PROMPT.format(history="", query=q)}])).strip()
    elif strat == "BACKTRACK":
        from backend.agents.qa.service import BACKTRACK_PROMPT
        from backend.core.llm_factory import get_llm
        llm = get_llm("qa", temperature=0.1)
        rq = (await llm.achat([{"role": "user", "content": BACKTRACK_PROMPT.format(
            query=q)}], max_tokens=128)).strip().split("\n")[0].strip()
    elif strat == "SUBQUERY":
        from backend.agents.qa.service import MULTI_QUERY_REWRITE_PROMPT
        from backend.core.llm_factory import get_llm
        llm = get_llm("qa", temperature=0.3)
        raw = await llm.achat([{"role": "user", "content":
                                MULTI_QUERY_REWRITE_PROMPT.format(
                                    last_answer="（无上一轮回答）", query=q)}])
        rq = " / ".join(l.lstrip("0123456789.-）)、 ").strip()
                        for l in raw.strip().split("\n") if len(l.strip()) > 3)
    else:
        rq = None

    if rq:
        print(f"\n改写后 query: {rq[:200]}")
        rq_conf, rq_tops = run_retrieve(rq, s)
        print(f"[{strat} 改写检索] conf={rq_conf:.4f}")
        for i, t in enumerate(rq_tops, 1):
            print(f"   {i}. {t}")
        print(f"\nΔ conf = {rq_conf - base_conf:+.4f}")


if __name__ == "__main__":
    asyncio.run(main())
