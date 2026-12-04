# DeliRAG · 智慧出品熟食连锁智能问答系统

基于 **FAQ 热路径 + 轻量分层 RAG 流水线** 的熟食连锁企业知识问答系统，
面向**加盟商与终端顾客**两类外部用户（门店内部不使用），
回答产品规格价格、加盟与批发政策、食品安全与储存、冷链配送等问题。

> **第二版（pgvector-lite，2026-10）**：检索层从 Milvus + etcd + MinIO 三件套
> 换成 **ParadeDB 单容器**（pgvector 稠密 + pg_search 稀疏，两路各发一条 SQL、
> 在 Python 应用层做 RRF 融合，见 `core/fusion.py`），
> embedding / reranker 支持**本地模型与 SiliconFlow 云 API 双后端**，整机可在
> 4GB 内存的云服务器上以纯 CPU 运行。编排层已去除 LangGraph，改为 `QAService` 显式流水线。
> 置信路由已迭代为**三档**（完整作答 / PARTIAL 部分可答 / 固定话术兜底，门限 0.30 / 0.03）。
> 课程原始版本（`rag_qa/` + `mysql_qa/` + `new_main.py`）已整体移除，
> 旧文档归档在 `_归档_旧版本文档/`（确认无误后可整目录删除）。
> 面试速查见 `docs/面试速查_DeliRAG.md`。

---

## 一、系统架构

```mermaid
flowchart TD
    U(["用户 / 浏览器"]) --> API["FastAPI · backend/main.py<br/>REST + WebSocket 流式"]

    API --> FAQ["① faq_check<br/>BM25 + jieba + softmax（≥ 0.80）<br/>→ 槽位校验 + 语义复核（灰度）"]
    FAQ -->|"四闸全过"| HIT(["直接返回<br/>零在线 API 调用"])
    FAQ -->|"未命中/任一闸不过"| CLS

    subgraph G["问答流水线 · backend/agents/qa/service.py"]
        CLS["② 意图分类<br/>规则 → BERT 二分类 → LLM 策略选择"]
        CLS -->|GENERAL| GEN["闲聊直答，不检索"]
        CLS -->|SPECIALIZED + 策略| STR["③ 四策略<br/>DIRECT / HYDE / SUBQUERY / BACKTRACK"]
        STR --> RET

        RET["④ retrieve · 父子块双路召回<br/>pgvector HNSW 稠密 + pg_search BM25 稀疏<br/>两路各发 SQL → 应用层 RRF 融合 → bge-reranker 精排"]
        RET -->|"top1 ≥ 0.30"| RAG["⑤ generate_rag<br/>严格依据知识库 + 来源标注"]
        RET -->|"0.03 ≤ top1 < 0.30 且有有效块"| PART["⑤-bis PARTIAL 克制作答<br/>只答有据部分，缺口转人工"]
        RET -->|"top1 < 0.03 或零有效块"| FB["⑥ 固定话术转人工（不调 LLM）"]
        PART --> PEND["⑦ 入待补充队列 knowledge_pending"]
        FB --> PEND
    end

    HIT --> MEM["⑧ save_memory<br/>MySQL 会话历史"]
    GEN --> MEM
    RAG --> MEM
    PART --> MEM
    PEND --> MEM
    MEM --> OUT(["返回答案"])

    subgraph OFF["离线支撑 · scripts/"]
        ING["build_knowledge_base.py<br/>加载 → 父子分块 1200/300/64 → Contextual RAG → 编码"]
        PSTORE[("ParadeDB 单容器 · kb_chunks<br/>HNSW(vector) + paradedb BM25 索引")]
        ING --> PSTORE
    end
    PSTORE -.->|"在线检索"| RET
```

**设计取向三句话**：成本上省（FAQ 命中零大模型调用）、安全上收（低置信拒答不硬编）、
检索上分策略（不同问题类型走不同检索路径，不是一个检索法打天下）。

---

## 二、技术栈

| 层 | 技术 |
|---|---|
| 编排 | **`QAService` 显式流水线**（去 LangGraph；四策略 DIRECT / HYDE / SUBQUERY / BACKTRACK） |
| 接入 | FastAPI + Uvicorn + WebSocket 流式（`start / token / end`） |
| 大模型 | **DeepSeek `deepseek-chat`**（OpenAI 兼容端点，`.env.local` 可换厂商） |
| FAQ 热路径 | MySQL 8（`faq` 表，99 条）+ Redis 7（答案缓存 Cache-Aside + 语料缓存，`deli:` 前缀隔离）+ rank_bm25 + jieba 领域词；**四道闸**：缓存 → softmax ≥ 0.80 → 规则槽位校验 → 本地 bge-small 语义复核（末道默认关、灰度） |
| 向量库 | **ParadeDB 0.25.11（PostgreSQL 17）单容器**：`pgvector` 0.8.4 稠密向量（HNSW，cosine）+ `pg_search` 0.25.11 稀疏检索（Lindera 中文分词 BM25）；两路各发一条 SQL 取候选，**RRF（k=60）融合在 Python 应用层 `core/fusion.py` 完成**（另支持 weighted_rrf / combmnz） |
| Embedding | **双后端可切换**：本地 `bge-small-zh-v1.5`（512 维，sentence-transformers）/ SiliconFlow `bge-m3`（1024 维，免费额度） |
| 精排 | **双后端可切换**：本地 `bge-reranker-large`（CrossEncoder）/ SiliconFlow `bge-reranker-v2-m3`（HTTP 失败自动 RRF 分数兜底降级） |
| 意图分类 | 规则层 + **bert-base-chinese 微调二分类**（`models/classifier/bert_query_classifier`） |
| 文档入库 | md 按标题切 → **父子分块 1200/300/64**（子块携带父块全文冗余）→ 可选 **Contextual RAG** |
| 中间件 | Docker Compose 三容器：**ParadeDB + Redis + MySQL**（旧版 etcd / MinIO / Milvus 已移除） |

**端口**：ParadeDB/PostgreSQL `5434` · MySQL `3307` · Redis `6380`（6379 被别的项目占用）· Web `8082` · MCP `8001`

**资源画像**：本地模式全链路 CPU 可跑（embedding 仅 95MB / 512 维）；切 SiliconFlow 后端后
服务器只需跑分类器小模型，embedding 与 rerank 全部走云 API，适配 2核4GB 轻量服务器。

---

## 三、目录结构

```
deli_qa_system/
├── backend/                       # 应用代码（分层）
│   ├── main.py                    # FastAPI 入口：路由装配 + 启动预热 FAQ
│   ├── config.py                  # pydantic-settings 配置中心（.env.local 优先于 OS env）
│   ├── dependencies.py            # 依赖装配：FAQ / MySQL 单例
│   ├── api/v1/qa.py               # 路由：会话 / 查询 / WS 流式 / 历史 / 健康检查
│   ├── agents/qa/                 # ★ 问答流水线
│   │   ├── service.py             # QAService：分类 → 策略 → 检索 → 闸门 → 生成（astream_answer）
│   │   └── prompts.py             # 提示词（含食品安全红线）
│   ├── core/
│   │   ├── knowledge_base.py      # psycopg3 PG 客户端：双路召回 SQL / 父块提升 / upsert（单例）
│   │   ├── embeddings.py          # ★ embedding 双后端（Local bge-small / SiliconFlow bge-m3）+ 两层缓存
│   │   ├── fusion.py              # ★ RRF / WeightedRRF / CombMNZ 融合器
│   │   ├── reranker.py            # reranker 双后端 + retrieve() 一体化入口（含云 API 失败降级）
│   │   ├── query_classifier.py    # BERT 二分类（推理）
│   │   ├── strategy_selector.py   # LLM 四策略选择（失败默认 DIRECT）
│   │   ├── llm_factory.py         # 模型工厂（按用途缓存，禁止散落 init_chat_model）
│   │   ├── memory.py              # 滑动窗口会话裁剪
│   │   └── pending.py             # PARTIAL 灰区与兜底问题入待补充队列
│   ├── faq/                       # FAQ 通道：mysql_client / redis_client / bm25_search / slot_guard / preprocess
│   ├── ingest/                    # 文档加载（含 OCR）+ 切分
│   └── mcp/knowledge_base_server.py  # 把检索暴露为 MCP 工具（Streamable HTTP）
├── scripts/
│   ├── init_pg.py                 # ★ 建扩展 + kb_chunks 表与索引（HNSW + paradedb BM25）
│   ├── build_knowledge_base.py    # 文档入库全流程（含 docs/ 安全拦截）
│   ├── init_faq_data.py           # FAQ CSV → MySQL（增量同步）
│   ├── train_classifier.py        # 重训 BERT 分类器
│   └── evaluation/                # 评测工作台（datasets 题库 / pipeline 跑链路打分 / calibration 标定 / diagnostics 归因探针 / results 跑分产物 / reports 报告）
├── data/                          # ★ 唯一入库扫描根
│   ├── faq/deli_faq.csv           # 99 条问答对（+ 来源台账）
│   └── {product,safety,ops,franchise,supply}_data/   # 五类知识文档
├── models/classifier/bert_query_classifier/   # 微调分类器权重
├── bert_training/                 # 分类器训练集与生成提示词
├── docs/                          # 业务素材：访谈提纲、内部配方（★永不入库）、设计规范
└── static/                        # 前端页面
```

---

## 四、快速开始

```bash
# 0. 环境：Python 3.11（CUDA 可选，纯 CPU 也能跑）· 依赖见 requirements-win.txt
#    .env.local 需填好 LLM_API_KEY / LLM_BASE_URL；用云 embedding/rerank 再填 SF_API_KEY

# 1. 中间件（ParadeDB + Redis + MySQL 三容器）
docker compose up -d

# 2. 建表与索引（pgvector HNSW + pg_search Lindera BM25）
python scripts/init_pg.py --force

# 3. 导入 FAQ（幂等，只补缺失的问题）
python scripts/init_faq_data.py
#    ⚠️ 新增 FAQ 后必须清 Redis 语料缓存，否则 BM25 还用旧语料：
#    redis-cli -p 6380 DEL deli:qa_original_questions deli:qa_tokenized_questions

# 4. 知识库入库（--no-context 可跳过 Contextual RAG 加速）
python scripts/build_knowledge_base.py
#    当前语料：223 个子块（franchise 9 / ops 49 / product 134 / safety 10 / supply 21，
#    product 大头为价目表按行切的一商品一块）

# 5. 训练意图分类器（可选，权重已随项目提供）
#    无泄漏训练集 train.jsonl（867 条，已剔除 135 题 golden 冻结集）
python scripts/train_classifier.py --data bert_training/train.jsonl --epochs 3

# 6. 启动 Web 服务
python 启动服务.py                                        # 封装脚本（含环境自检）
#    或：python -m uvicorn backend.main:app --host 127.0.0.1 --port 8082

# 7. 环境自检
python verify_env.py
```

打开 `http://127.0.0.1:8082`。可选启动 MCP 检索服务：`python -m backend.mcp.knowledge_base_server`

**切云后端**：`.env.local` 设 `RERANK_BACKEND=siliconflow` / `EMBEDDING_BACKEND=siliconflow`。
注意 embedding 换 bge-m3 后维度变为 1024，必须重建表（`init_pg.py --force`）并全量重新入库。

---

## 五、关键参数（`backend/config.py`）

FAQ 命中后还要过槽位与语义两道复核才返回，任一不过即降级 RAG。置信路由为**三档**（精排 top1 原始分为置信度，非 sigmoid）。

| 参数 | 默认值 | 含义 |
|---|---|---|
| `faq_bm25_threshold` | **0.80** | FAQ softmax 命中阈值（2026-10-12 离线标定，原 0.85 为先验值；须与槽位校验成对生效） |
| `faq_slot_guard` | true | 属性槽位一致性规则校验（零模型）：问过期却命中价格类答非所问直接转 RAG |
| `faq_embedding_confirm` / `faq_embedding_min_score` | false / 0.88 | FAQ 第二道复核：本地 bge-small 校验 query 与 top1 命中问句是否同义（**默认关，灰度放量**，拿不到模型 fail-open） |
| `recall_candidate_limit` | 50 | 每路在 PG 内先取的候选池大小，RRF 融合后再截断 |
| `recall_top_k` / `rerank_top_k` | 10 / 3 | 融合后召回数 / 精排后保留数 |
| `fusion_strategy` / `rrf_k` | `rrf` / 60 | 双路融合策略（可选 weighted_rrf / combmnz）与 RRF 常数 |
| `fusion_dense_weight` / `fusion_sparse_weight` | 0.6 / 0.4 | weighted_rrf 下的两路权重 |
| `min_relevant_score` | **0.03** | 精排分低于此值视为召回噪声丢弃（2026-10-14 零 LLM 二维扫描由 0.05 标定） |
| `partial_confidence_threshold` | **0.03** | 灰区下界：conf ∈ [0.03, 0.30) 且有有效块 → PARTIAL 提示词只答有据部分 |
| `high_confidence_threshold` | **0.30** | conf ≥ 0.30 完整 RAG 作答；低于 partial 线或零有效块 → 固定话术零生成（180 题冻结集扫描由 0.45 标定，换 reranker 后端必须重标） |
| `parent_chunk_size` / `child_chunk_size` / `chunk_overlap` | 1200 / 300 / 64 | 父子分块：子块精准命中，命中后提升到父块喂 LLM |
| `embedding_backend` / `embedding_dim` | local / 512 | local=bge-small-zh 512；siliconflow=bge-m3 1024（改维度必须重建库） |
| `rerank_backend` | local | local=bge-reranker-large；siliconflow=bge-reranker-v2-m3（现网配置走 siliconflow） |
| `contextual_rag` | true | 入库时给每个 chunk 加一句上下文描述 |
| `valid_sources` | product/safety/ops/franchise/supply | 五类知识过滤 |

---

## 六、数据来源与合规

| 数据 | 来源 | 状态 |
|---|---|---|
| 产品规格/价格/保质期 | 业务方价目表与产品资料 | 真实数据 |
| 食品安全/冷链/操作规范 | GB 31654-2021、GB 31605-2020、《餐饮服务食品安全操作规范》**要点整理稿** | 公开标准二次整理 |
| FAQ 99 条 | 业务方材料 + 行业通行做法 | 每条来源见 `data/faq/deli_faq_来源台账.md` |
| 分类器训练集 | LLM 按领域提示词生成 + 两轮人工质检 | 合成数据，已标注 |

**三条铁律**：

1. **内部配方绝不入库**：现拌凉菜精确配方是商业机密，归档在 `docs/内部配方_不入知识库.md`。
   `build_knowledge_base.py` 显式拦截 `docs/` 路径（`if "docs" in resolved.parts: raise`），
   物理隔离 —— 顾客问"你们黄瓜怎么拌的"套不出秘方。
2. **食品安全零幻觉**：保质期、温度、留样义务绝不能靠模型记忆回答。
   低置信走固定话术 + 人工电话，绝不硬答。
3. **价格与保质期标注时效**：答案为销售指导价 / 行业参考值，注明"以门店当日公示为准"。

---

## 七、实测数据

**v3 冻结评估集（180 题，SHA256 锁定，6 业务组 × 8 题型配额）**：
评估脚本默认走生产四策略链路，RAGAS 四指标 + 拒答专项 LLM 评委双轨打分
（RAGAS 对拒答题天然失灵，56 兜底 + 7 泄漏单列人工规则评委）。

- v3 基线跑批（2026-10-13，门限 0.45，云端 bge-m3 + v2-m3）：rag 124 / fallback 56，
  真实作答子集 124 题 RAGAS 为 faithfulness 0.65 / relevancy 0.67 / precision 0.89 / recall 0.82；
  兜底队列 56 题"不编造/引导/得体"三率 100%，但 20 题可答内容被整体丢弃（过度拒答）
- 评估自曝 2 起高危编造（已逐 span 复核）：h-004 香辣毛豆把其他 SKU 的规格价换算后编造
  零售价（10 分）、h-009 库存题核心拒对但附加无依据报价（25 分）—— 是后续
  "答案数字 groundedness 校验"待办的直接来源
- **门限标定 0.45 → 0.03/0.03/0.30**：高置信线一维扫描（召回 0.869→0.916、误放仅 +1，
  红线题 conf≈0.280 不被触碰）+ 精排线/partial 线零 LLM 二维联扫（单降一维无效，误拒 12→5）；
  v3.1 跑批 rag 142 / partial 32 / fallback 6，**应答覆盖 174/180（96.7%）**，无新增红线误放

**FAQ 热路径标定（2026-10-12 起，99 条线上语料）**：softmax 阈值 0.85→0.80 并与槽位校验
成对生效（单降阈值误放行率 44%，加槽位 3.7%，加语义复核 0.2%）；语义复核默认关闭灰度放量，
容器内端到端复测脚本 `scripts/evaluation/diagnostics/verify_faq_cascade.py`。

**第一版 RAGAS 基线（Milvus + BGE-M3，15 题，历史对照，样本不同不可与 v3 直接比较）**：
有语料 13 题 faithfulness 0.843 / 核心 7 题 1.00；3 道无语料题正确转人工被指标记 0。
早期 4 题探针（2026-10-09，本地双模型）判定全部符合预期。逐题明细见
`scripts/evaluation/reports/评估报告_RAGAS.md`。

---

## 八、已知限制与后续规划

**限制（诚实清单）**：

1. `data/franchise_data/` 语料较少（9 块），部分加盟类问题仍会转人工；另有 7 个主题
   （品牌名/上新/包装形式/选品/生熟混放/自提/账期/区域保护）零召回，属真漏召待补库
2. 价目表已按商品行重切并入库（132 商品 → 133 自解释节），**但 RAGAS 未复跑，提升幅度未知**
3. BM25 是词汇匹配：语义相近但意图不同的问题可能误命中 —— 现靠 0.80 阈值 + 槽位校验压住，
   语义复核（embedding cascade）仍处灰度、默认关闭
4. 置信闸门只看精排 top1 分数，**不校验答案数字是否有出处**：v3 已实证 2 起高危编造
   （SKU 别名混淆 + 价格缺口硬答，h-004/h-009），高相似块仍可能过闸
5. **云 reranker 持续故障时的兜底分区间（0.5~0.85）高于高置信门限 0.30**：故障期只要有
   召回块即全部放行生成，闸门被架空，需把兜底分压到门限下并加熔断
6. SUBQUERY 策略二次精排仍用原始口语问题，子查询捞回的父块可能被误杀
7. 接口无鉴权/无限流（见规划中的上线阻塞项）；荤菜保质期为行业估计值，待业务方确认

**规划**：

- [ ] **答案 groundedness 校验**：抽答案中的价格/温度/数字在 context 逐个子串匹配，
      无出处则删句或转人工（直接针对 h-004/h-009）
- [ ] rerank 故障兜底分区间修正 + 通道熔断告警
- [ ] FAQ 语义复核灰度转正（现网开关 `FAQ_EMBEDDING_CONFIRM`）
- [ ] SUBQUERY 二次精排改用子查询拼接串，v3 子集配对 A/B 验证
- [ ] 4GB 云服务器部署验证（CPU torch + 2GB swap + 阿里云镜像加速）
- [ ] 13 题真漏召主题补知识库；FAQ 语料扩充至 150+（问题面见 `docs/竞品问题挖掘清单.md`）
- [ ] **角色权限（上线阻塞项）**：加盟商可见批发价与加盟政策，终端顾客不可见；
      当前系统**无任何鉴权**，两类用户共用同一套知识库
- [ ] 知识时效性治理：价格/政策类文档的版本与生效日期管理

---

## 九、工程侧要点（值得一看的实现）

- **双路各发一条 SQL、融合在应用层**：稠密路 `ORDER BY embedding <=> %s LIMIT 50` 走 HNSW，
  稀疏路 `content @@@ paradedb.boolean(should => term(...))` 走 BM25（bag-of-words），
  两路候选回 Python 后由 `core/fusion.py` 按名次算 RRF（`1/(60+rank)` 求和，另支持
  weighted_rrf / combmnz）；名次融合天然免疫两路分数量纲不一致，无需跨路归一化
- **pg_search 0.25 的真实语法坑**（与网上旧文档完全不同）：
  中文 BM25 用 `content::pdb.lindera(chinese)`（schema 是 **pdb** 不是 paradedb），
  建索引走 `CREATE INDEX ... USING paradedb`（已无 `create_bm25` 存储过程）；
  `@@@ '冷藏温度'` 默认按**相邻短语**匹配会 0 命中，必须 `boolean(should => term(...)[])`
  做 bag-of-words OR，查询词要在库内用同一 Lindera 分词器先切
- **云后端降级**：SiliconFlow rerank 超时/429 时自动用 RRF 排名映射兜底分，
  embedding 失败则降级为纯 BM25 单路召回，不向前端抛技术错误
- **embedding 两层缓存**：进程内 dict + Redis（key 为内容 sha256），换后端不污染旧缓存
- **同步推理不阻塞事件循环**：编码、rerank、BM25、MySQL 全走 `asyncio.to_thread`
- **全链路降级**：MySQL / Redis / ParadeDB / LLM 任一不可用都有降级路径
- **入库幂等**：`ON CONFLICT (id) DO UPDATE`，子块冗余携带 `parent_content` 支撑父块提升
- **两个真实坑**：BGE 权重必须放纯 ASCII 路径（中文路径 sentencepiece 读不了）；
  embedding 换模型维度变化（512→1024）必须重建表并全量重灌，向量列维度不兼容

---

## 十、相关文档

- `docs/面试速查_DeliRAG.md` — 面试拆解（主链路 / 追问应答 / 翻车点清单）
- `scripts/evaluation/reports/评估报告_RAGAS.md` — v3 180 题跑批、0.45→0.30 门限标定与拒答专项评委明细
- `docs/DESIGN-SPEC.md` / `docs/REJECT-LIST.md` — 前端设计规范与否决清单
- `.trae/documents/deli_rag_refactor_plan.md` — 第一版重构的规划与决策记录
