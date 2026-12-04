# scripts/diag_recall.py
# 召回诊断：对指定 query 打印 lindera 分词、双路命中数、
# 融合后 Top-N 子块的来源标题，以及 rerank 后的最终父块与分数。
# 用法（容器内）：python scripts/diag_recall.py "问题文本" [topn]

import sys

from backend.config import get_settings
from backend.core.embeddings import get_embedder
from backend.core.fusion import get_fusion
from backend.core.knowledge_base import KnowledgeBaseClient
from backend.core.reranker import get_reranker


def main():
    q = sys.argv[1]
    topn = int(sys.argv[2]) if len(sys.argv) > 2 else 20
    s = get_settings()
    kb = KnowledgeBaseClient()

    vec = get_embedder().encode_query(q)
    toks = kb._lindera_tokens(q)
    dense = kb._dense_lane(vec, s.default_tenant_id, None, s.recall_candidate_limit)
    sparse = kb._sparse_lane(toks, s.default_tenant_id, None, s.recall_candidate_limit)
    print(f"QUERY: {q}")
    print(f"tokens: {toks}")
    print(f"dense hits={len(dense)}  sparse hits={len(sparse)}")

    fused = get_fusion().fuse(dense, sparse, 50)
    fscore = dict(fused)

    cands50 = kb.hybrid_search(query_text=q, query_embedding=vec, top_k=50,
                               tenant_id=s.default_tenant_id)
    print(f"\n-- 融合后 Top{topn} 子块 --")
    for rank, c in enumerate(cands50[:topn], 1):
        md = c.get("metadata", {})
        print(f"  {rank:2d}. [{c.get('score',0):.4f}] {md.get('source_name','?')[:52]}"
              f" | idx={md.get('chunk_index')} | "
              f"{(c.get('content') or '').replace(chr(10),' ')[:44]}")

    # sparse lane 单独排名：看纯 BM25 能否捞到目标
    sp_map = {h.id: (i + 1, h.score) for i, h in enumerate(sparse)}
    print(f"\n-- sparse lane 里上述候选的 BM25 排名 --")
    for rank, c in enumerate(cands50[:topn], 1):
        pass  # 占位，下方 rerank 段给出结论

    # rerank 后的最终父块
    cands = kb.hybrid_search(query_text=q, query_embedding=vec, top_k=s.recall_top_k,
                             tenant_id=s.default_tenant_id)
    parents = kb.promote_to_parents(cands)
    ranked, conf = get_reranker().rerank_with_confidence(
        q, parents, top_k=s.rerank_top_k, min_score=s.min_relevant_score)
    print(f"\n-- rerank 后 (conf={conf:.4f}) --")
    for rank, d in enumerate(ranked, 1):
        src = (d.metadata or {}).get("source_name", "?")
        print(f"  {rank}. [{getattr(d,'score',0):.4f}] {src[:70]}")


if __name__ == "__main__":
    main()
