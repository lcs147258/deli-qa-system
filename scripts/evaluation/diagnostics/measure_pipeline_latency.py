# -*- coding: utf-8 -*-
"""
RAG 冷路径端到端延迟实测（分段计时）。

为什么要做这个
--------------
项目里从没量过「一次 RAG 问答到底花多久」。面试或方案评审时说"LLM 很慢所以要靠
FAQ 兜住"，没有数字支撑就是空话。本脚本把链路拆成六段单独计时，拿到可引用的量级。

测什么
------
  1. lindera 分词（库内）
  2. dense lane（pgvector HNSW，LIMIT 50）
  3. sparse lane（ParadeDB BM25，LIMIT 50）
  4. embedding API（SiliconFlow bge-m3，1 条 query）
  5. rerank API（SiliconFlow bge-reranker-v2-m3，10 条候选）
  6. LLM（DeepSeek deepseek-chat，非流式）

注意（这些会直接影响数字，别忽略）
----------------------------------
- **SiliconFlow 有连接池冷启动**：本机实测复用连接 0.11s，**新建连接 42s**。
  所以每段都先发一次预热请求再计时，否则测到的是建连时间不是推理时间。
- 计时只测**服务端往返**，不含项目自身的 Python 开销、序列化、父块回升。
- LLM 段用 `max_tokens=300` 的短答案；线上 `LLM_MAX_TOKENS=2048`，实际会更慢。
- 知识库规模只有 82 个 chunk，召回延迟**不能外推到大规模库**。

用法
----
python scripts/evaluation/diagnostics/measure_pipeline_latency.py
python scripts/evaluation/diagnostics/measure_pipeline_latency.py -q "虎皮鸡爪多少钱" -n 5

依赖：httpx psycopg[binary]
"""

import argparse
import os
import sys
import time

import httpx
import psycopg

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)

ENV_FILE = os.path.join(ROOT, ".env.local")


def load_env(path=ENV_FILE):
    cfg = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                cfg[k.strip()] = v.strip()
    return cfg


def stat(values):
    return f"min {min(values)*1000:.0f}ms / 中位 {sorted(values)[len(values)//2]*1000:.0f}ms / max {max(values)*1000:.0f}ms"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-q", "--query", default="卤味放冰箱能放几天")
    ap.add_argument("-n", "--repeat", type=int, default=3,
                    help="每段重复次数（预热之外）")
    args = ap.parse_args()

    cfg = load_env()
    query = args.query
    rows = []

    # ── 数据库段 ──────────────────────────────────────────────
    conn = psycopg.connect(
        host=cfg["PG_HOST"], port=cfg["PG_PORT"], user=cfg["PG_USER"],
        password=cfg["PG_PASSWORD"], dbname=cfg["PG_DATABASE"],
        row_factory=psycopg.rows.dict_row)
    cur = conn.cursor()

    cur.execute("SELECT count(*) AS c FROM kb_chunks")
    n_chunks = cur.fetchone()["c"]
    cur.execute("SELECT tenant_id FROM kb_chunks LIMIT 1")
    row = cur.fetchone()
    tenant_id = row["tenant_id"] if row else ""
    print(f"知识库：{n_chunks} 个 chunk | tenant_id={tenant_id!r} | 查询：{query!r}\n")

    # 1. lindera 分词
    cur.execute("SELECT %s::pdb.lindera(chinese)::text[] AS t", (query,))
    toks = [t for t in (cur.fetchone()["t"] or []) if t.strip()]
    ts = []
    for _ in range(args.repeat):
        t0 = time.perf_counter()
        cur.execute("SELECT %s::pdb.lindera(chinese)::text[] AS t", (query,))
        cur.fetchone()
        ts.append(time.perf_counter() - t0)
    print(f"1) lindera 分词        {stat(ts)}   词项={toks}")
    rows.append(("lindera 分词", sorted(ts)[len(ts) // 2]))

    # ── embedding API（先预热，避开建连冷启动）────────────────
    sf = httpx.Client(timeout=120, trust_env=False)
    sf_headers = {"Authorization": f"Bearer {cfg['SF_API_KEY']}"}

    def embed(text):
        r = sf.post("https://api.siliconflow.cn/v1/embeddings",
                    headers=sf_headers,
                    json={"model": cfg.get("EMBEDDING_SF_MODEL", "BAAI/bge-m3"),
                          "input": [text], "encoding_format": "float"})
        r.raise_for_status()
        return r.json()["data"][0]["embedding"]

    t0 = time.perf_counter()
    embed(query)                                    # 预热，不计入
    print(f"   （embedding 预热建连 {time.perf_counter()-t0:.2f}s，不计入统计）")
    vec = embed(query)

    # 2. dense lane
    vs = "[" + ",".join(str(float(x)) for x in vec) + "]"
    ts = []
    for _ in range(args.repeat):
        t0 = time.perf_counter()
        cur.execute(
            "SELECT id, 1-(embedding <=> %s::vector) AS d FROM kb_chunks "
            "WHERE tenant_id=%s ORDER BY embedding <=> %s::vector LIMIT 50",
            (vs, tenant_id, vs))
        r = cur.fetchall()
        ts.append(time.perf_counter() - t0)
    print(f"2) dense lane (HNSW)   {stat(ts)}   返回 {len(r)} 条")
    rows.append(("dense lane", sorted(ts)[len(ts) // 2]))

    # 3. sparse lane
    if toks:
        ph = ", ".join(["paradedb.term('content', %s)"] * len(toks))
        ts = []
        for _ in range(args.repeat):
            t0 = time.perf_counter()
            cur.execute(
                f"SELECT id, paradedb.score(id) AS b FROM kb_chunks "
                f"WHERE content @@@ paradedb.boolean(should => ARRAY[{ph}]) "
                f"AND tenant_id=%s ORDER BY paradedb.score(id) DESC LIMIT 50",
                (*toks, tenant_id))
            r = cur.fetchall()
            ts.append(time.perf_counter() - t0)
        print(f"3) sparse lane (BM25)  {stat(ts)}   返回 {len(r)} 条")
        rows.append(("sparse lane", sorted(ts)[len(ts) // 2]))

    # 4. embedding API
    ts = []
    for _ in range(args.repeat):
        t0 = time.perf_counter()
        embed(query)
        ts.append(time.perf_counter() - t0)
    print(f"4) embedding API       {stat(ts)}   (bge-m3, 1 条)")
    rows.append(("embedding API", sorted(ts)[len(ts) // 2]))

    # 5. rerank API
    docs = [f"熟食储存说明第{i}条：卤制品应在0-4摄氏度冷藏保存，建议24小时内食用完毕，"
            f"超过时间需彻底加热后食用。本条用于模拟候选文档长度。" for i in range(1, 11)]
    t0 = time.perf_counter()
    sf.post("https://api.siliconflow.cn/v1/rerank", headers=sf_headers,
            json={"model": cfg.get("RERANK_SF_MODEL", "BAAI/bge-reranker-v2-m3"),
                  "query": query, "documents": docs, "top_n": 3})   # 预热
    print(f"   （rerank 预热建连 {time.perf_counter()-t0:.2f}s，不计入统计）")
    ts = []
    for _ in range(args.repeat):
        t0 = time.perf_counter()
        sf.post("https://api.siliconflow.cn/v1/rerank", headers=sf_headers,
                json={"model": cfg.get("RERANK_SF_MODEL", "BAAI/bge-reranker-v2-m3"),
                      "query": query, "documents": docs, "top_n": 3})
        ts.append(time.perf_counter() - t0)
    print(f"5) rerank API          {stat(ts)}   (v2-m3, 10 条候选)")
    rows.append(("rerank API", sorted(ts)[len(ts) // 2]))

    # 6. LLM
    ds = httpx.Client(timeout=120, trust_env=False)
    ds_headers = {"Authorization": f"Bearer {cfg['LLM_API_KEY']}"}
    body = {"model": cfg.get("LLM_MODEL", "deepseek-chat"),
            "temperature": 0, "max_tokens": 300,
            "messages": [
                {"role": "system", "content": "你是熟食连锁客服，只依据资料回答，简洁。"},
                {"role": "user", "content":
                    "资料：卤制品应在0-4摄氏度冷藏保存，建议24小时内食用完毕。\n\n"
                    f"问题：{query}"}]}
    ts = []
    for _ in range(args.repeat):
        t0 = time.perf_counter()
        r = ds.post("https://api.deepseek.com/chat/completions",
                    headers=ds_headers, json=body)
        r.raise_for_status()
        ts.append(time.perf_counter() - t0)
    print(f"6) LLM (DeepSeek)      {stat(ts)}   (非流式, max_tokens=300)")
    rows.append(("LLM", sorted(ts)[len(ts) // 2]))

    # ── 汇总 ──────────────────────────────────────────────────
    total = sum(v for _, v in rows)
    print("\n" + "─" * 52)
    print(f"{'环节':<20}{'中位耗时':>14}{'占比':>10}")
    for name, v in rows:
        print(f"{name:<20}{v*1000:>12.1f}ms{v/total:>10.1%}")
    print(f"{'合计':<20}{total*1000:>12.1f}ms{1.0:>10.1%}")
    print("─" * 52)
    print(f"\n对照：FAQ 热路径命中（本地 BM25，此前实测）0.21 ms")
    print(f"      RAG 冷路径 ≈ {total*1000:.0f} ms，约 {total/0.00021:.0f} 倍")

    print("\n⚠ 限定条件：")
    print(f"  · 知识库仅 {n_chunks} 个 chunk，召回延迟不能外推到大规模库")
    print("  · LLM 用 300 token 短答案，线上 2048 上限会更慢")
    print("  · 只测服务端往返，不含 Python 开销 / 父块回升 / 序列化")
    print("  · 单次测量，非长期监控；网络抖动会显著影响 API 段")
    return 0


if __name__ == "__main__":
    sys.exit(main())
