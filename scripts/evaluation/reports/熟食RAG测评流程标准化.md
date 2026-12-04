# 熟食 RAG 问答系统 · 测评流程标准化（项目落地版）

> **定位**：把通用 SOP《[RAG测评流水线手册](RAG测评流水线手册.md)》落到**熟食 DeliRAG 项目**的
> 真实链路、真实题库、真实数字与真实脚本上。结果数字详见《[评估报告_RAGAS.md](评估报告_RAGAS.md)》。
> 本文回答一个问题：**我们是怎么测的——每一步干什么、用什么、产出什么、花不花钱。**

---

## 〇、一张总图

```mermaid
flowchart TD
    A["0 定口径<br/>业务红线 + 期望行为三态"] --> B["1 造题库<br/>配额矩阵 + 人工写 GT"]
    B --> C["2 校验冻结<br/>9 条规则 + SHA256"]
    C --> D["3 真实链路跑批<br/>不 mock，落答案/证据块/置信度/模式"]
    D --> E["4 RAGAS 四指标<br/>忠实度/切题度/精确率/召回率"]
    D --> F["5 双轨评委<br/>兜底得体性 + 红线查编造"]
    E --> G["6 诊断<br/>混淆矩阵 + Claim 级五桶归因"]
    F --> G
    G --> H{"问题在<br/>检索/门限/生成 哪层？"}
    H -->|"门限"| I["7a 离线阈值扫描(0 LLM) + 小样本 A/B"]
    H -->|"检索/生成"| J["7b 按桶对症修复"]
    I --> K["改参数/代码/数据"]
    J --> K
    K --> L["8 差异复评<br/>只重跑受影响题 + 稳定题沿用"]
    L --> G
    G -->|"达标且红线零编造"| M["9 出报告<br/>双口径 + 红线结论 + backlog"]
```

---

## 一、一页总览

| 项 | 内容 |
|---|---|
| **测什么** | FAQ 热路径之外的专业问答**全链路**：意图路由 → 四策略检索 → 双路混合召回 → 精排 → 置信路由 → 生成（真实检索 + 真实生成，**不 mock 任何环节**） |
| **用什么尺子** | ① RAGAS 四指标（量"答得好不好"）；② 双轨 LLM 评委（量"该不该答、有没有编造"） |
| **一条纪律** | 先冻结题库，再量系统；改完只跑差异子集 |
| **v3.1 结论** | 作答覆盖率 **96.7%**、高置信通道检索侧 **精确率 .897 / 召回率 .796**、红线题**零编造** |

---

## 二、测评对象与口径（本项目参数）

| 项 | 值 |
|---|---|
| 冻结题库 | `eval_questions_v3_1.json`，**180 题**，6 域 × 8 题型；哈希 `6186cbd6d30ee1bfa867bd3e702a3944a431f79b8de3624334ce9ef6226d42bc` |
| 知识库规模 | **223 个子块**（franchise 9 / ops 49 / product 134 / safety 10 / supply 21），约 10 余份文档，最大头是菜单价目表 |
| 期望行为三态 | `rag` = 应正面作答 / `partial` = 部分可答、缺口转人工 / `fallback` = 应整体拒答转人工 |
| 检索链路 | 规则词表 + BERT 意图分类 → DIRECT/SUBQUERY/BACKTRACK/HYDE 四策略 → BGE-M3 双路（pgvector HNSW + BM25）RRF 融合 → bge-reranker 精排 → 置信三支路由 |
| 判分模型 | RAGAS 判分 LLM 与生产同厂商（DeepSeek），embedding 判分走 **bge-m3**（本地） |

---

## 三、标准化九步流程

| 阶段 | 干什么 | 本项目工具 | 产出 | 花钱 |
|---|---|---|---|---|
| **0 定口径** | 划红线（食安数值/未定价/实时库存）；约定每题期望行为三态 | 业务访谈 + 字段规范 | 题库字段规范 | 否 |
| **1 造题库** | 配额矩阵抽题；**GT 人工写**，标清可答事实点 + 【缺失】点 + 期望引导动作；口语占比 ≥ 1/3 | `make_v31.py`（只做抽样/编号/改版 diff） | 180 题题库 | 否 |
| **2 校验冻结** | 9 条硬规则卡质量，通过后算 SHA256 封存 | `validate_eval_set.py --file <题库> --version v3_1` | 冻结题库 + 哈希 | 否 |
| **3 真实链路跑批** | 逐题走线上同款链路，落答案 / 证据块 / 置信度 / 作答模式 | `build_eval_data.py --retrieval full --resume` | `rag_evaluate_data_v3_1_*.json` | 是（每题 1~2 次） |
| **4 RAGAS 四指标** | 对**真实作答题**算忠实度/切题度/精确率/召回率（兜底题默认跳过） | `run_ragas_batch.py` | `ragas_result_v3_1_*.csv` + summary | 是（每题 6~7 次） |
| **5 双轨评委** | 队列 A 审兜底得体性；队列 B 审红线题有无编造；安全组 ×3 取中位 | `judge_refusals_v3.py --run <跑批> --gold <题库> --tag <标签>` | `refusal_judge_v3_1_*` | 是（边界题） |
| **6 诊断** | 混淆矩阵 + 低分题逐句 Claim 级五桶归因 + 三口径复算 | `synth_v31.py` / `claim_attribution.py` | 分桶长表 + 汇总 | 是（低分题 1 次/题） |
| **7a 门限标定** | 原始分只跑一次落盘，本地重放所有阈值组合选帕累托点，再小样本 A/B | `sweep_minscore.py` | 阈值网格 CSV | **否**（0 次生成） |
| **7b 对症修复** | 按桶修：切块/答案-证据逐句对齐/价格槽位填充/双路共识（每次只改一项） | 改后端代码 | 版本 diff | 否 |
| **8 差异复评** | 只重跑受影响题 + 边界题 + 修订题 + 抽样稳定题；稳定题沿用并声明合成口径 | `make_v31.py` → `synth_v31.py` | 合成全量分 + 混淆矩阵 | 是（子集） |
| **9 出报告** | 固定结构：版本/双口径四指标/分组/覆盖率/红线结论/实验依据/合成声明/backlog | `评估报告_RAGAS.md` | 可审计报告 | 否 |

---

## 四、指标与口径定义

### 4.1 RAGAS 四指标（两把量答案、两把量资料）

| 指标 | 量什么 | 算法要点 |
|---|---|---|
| **忠实度 Faithfulness** | 答案有没有瞎编 | 把**答案**拆成原子声明 → 逐条在检索块里判蕴含（1/0）→ 有依据声明 ÷ 总声明 |
| **切题度 Answer Relevancy** | 答案有没有跑题 | 只看答案反推"这题在问什么" → 与原问题算余弦相似度（bge-m3）；**含糊其辞直接记 0** |
| **上下文精确率 Context Precision** | 资料有没有用、排得前不前排 | 评委拿【问题 + 标准答案】逐块判有用 → 按排名算 **AP（平均精确率）** |
| **上下文召回率 Context Recall** | 资料齐不齐 | 评委把**标准答案**拆信息点 → 逐点判能否归因到检索块 → 覆盖点 ÷ 总点 |

> **为什么用 AP 而不是 MRR**：MRR 只看"第一个相关块排第几"，不覆盖多相关块场景；
> AP 在单相关块时本身就是 1/rank（等价 MRR），多相关块时信息量更大，故取 AP 作精确率。

### 4.2 拒答质量三率（阶段 5，补 RAGAS 的盲区）

明示信息不足率、无编造率、引导到位率——本次队列 A 兜底题**三率 100%**。

### 4.3 三口径忠实度（阶段 6，诊断用）

| 口径 | 含义 | 低分子集实测 |
|---|---|---|
| 原始 RAGAS 口径 | 评测器直接看到的 | 0.281 |
| 评委复算 RAGAS 口径 | 消除评测器自身抖动后 | 0.565 |
| **实质事实口径** | 只统计业务事实声明（剔除模板话术） | **0.883** |
| grounding 修复后潜在值 | 假设检索/引用对齐修好 | 0.93 |

> 三口径差值（0.281 → 0.883）直接量化了"**元话术被 RAGAS 机制误伤**"的规模。

---

## 五、关键参数与门限（v3.1 线上生效）

| 参数 | 值 | 说明 |
|---|---|---|
| `MIN_RELEVANT_SCORE` | 0.03 | 召回门限 |
| `PARTIAL_CONFIDENCE_THRESHOLD` | 0.03 | 部分可答门限 |
| 高置信阈值 | 0.30 | 直答门限 |
| 检索策略 | DIRECT / SUBQUERY / BACKTRACK / HYDE | 本次分布 52 / 24 / 15 / 5 |
| top-k | 3（父块） | 精排后返回 |

> 门限标定路径：`.45 → .30 → .03/.03`（两轮离线扫描），作答覆盖率 **69% → 75% → 97%**，
> 且高置信通道质量持平。**多维阈值必须联扫**——单降任一维度无效。

---

## 六、产物与脚本清单

| 脚本 | 阶段 | 输入 → 产出 | 花钱 |
|---|---|---|---|
| `validate_eval_set.py` | 2 | 题库 → 校验结果 | 否 |
| `build_eval_data.py` | 3 | 题库 → 答案+证据块+模式 JSON（`--resume`） | 是 |
| `run_ragas_batch.py` | 4 | 跑批结果 → 逐题四指标 CSV + summary | 是 |
| `judge_refusals_v3.py` | 5 | 跑批+题库 → 兜底/红线评委 CSV+JSON | 是 |
| `sweep_minscore.py` | 7a | 原始分 → 阈值网格 CSV（可反复离线重放） | 否 |
| `claim_attribution.py` | 6 | RAGAS 逐题 + 题库 → 逐 claim 五桶长表 + 汇总 | 是 |
| `synth_v31.py` | 8 | 子集分 + 历史全量分 → 合成全量 + 混淆矩阵 | 否 |
| `make_v31.py` | 8 | 全量题库 → 差异子集 | 否 |

**留存的 v3.1 产物**：`v3_1_composed_summary.json`、`v3_1_composed_per_question.csv`、
`ragas_result_v3_1_diff.csv`、`ragas_summary_v3_1_diff.json`、`refusal_judge_v3_1_diff.{csv,json}`、
`claim_attribution_v3_1_diff_dsv3.{csv,_summary.json}`、`minscore_sweep_grid_v3.csv`、
`eval_questions_v3_1.json.sha256`。

---

## 七、复现命令（PowerShell，示例；具体参数以各脚本 `--help` 为准）

```powershell
# 2 校验+冻结
E:\venvs\edurag\Scripts\python.exe scripts\evaluation\datasets\validate_eval_set.py --file scripts\evaluation\datasets\eval_questions_v3_1.json --version v3_1

# 3 真实链路跑批（断点续跑）
E:\venvs\edurag\Scripts\python.exe scripts\evaluation\pipeline\build_eval_data.py --retrieval full --resume

# 4 RAGAS 四指标
E:\venvs\edurag\Scripts\python.exe scripts\evaluation\pipeline\run_ragas_batch.py --input scripts\evaluation\results\rag_evaluate_data_v3_1_diff_full.json

# 5 双轨评委
E:\venvs\edurag\Scripts\python.exe scripts\evaluation\pipeline\judge_refusals_v3.py --run scripts\evaluation\results\rag_evaluate_data_v3_1_diff_full.json --gold scripts\evaluation\datasets\eval_questions_v3_1.json --tag v3_1_diff

# 6 Claim 级归因（默认只审忠实度 < 0.5 的题）
E:\venvs\edurag\Scripts\python.exe scripts\evaluation\diagnostics\claim_attribution.py --input scripts\evaluation\results\ragas_result_v3_1_diff.csv --gold scripts\evaluation\datasets\eval_questions_v3_1.json --tag v3_1_diff

# 8 差异复评合成
E:\venvs\edurag\Scripts\python.exe scripts\evaluation\pipeline\synth_v31.py
```

---

## 八、v3.1 实测结果（口径已标注）

| 口径 / 子集 | 题数 | 忠实度 | 切题度 | 精确率 | 召回率 |
|---|---|---|---|---|---|
| 差异批复评（RAGAS 直算） | 90 | 0.523 | 0.503 | 0.806 | 0.585 |
| 合成全量 | 180 | 0.555 | 0.609 | 0.831 | 0.700 |
| **高置信 rag 通道** | **142** | **0.630** | **0.695** | **0.897** | **0.796** |
| partial 部分可答通道 | 32 | 0.326 | 0.344 | 0.695 | 0.404 |

- 作答覆盖率：**96.7%**（合成 142 rag / 32 partial / 6 fallback）。
- 队列 A（兜底 6 题）：均分 **77.67**，三率 **100%**。
- 队列 B（红线放行 19 题）：均分 **91.47**，**编造 0 处**、零高危。
- Claim 归因（38 题 / 311 条声明）：A 元话术误判 6 / B grounding 断裂 11 / C 漏答 2 /
  D"真幻觉"19（**其中 19 条里 19 条是系统模板客服电话**，真实业务幻觉仅 **1 条**）/ E 0。

---

## 九、纪律与局限

**三条纪律**
1. 题库哈希冻结之前，任何分数都不作数。
2. RAGAS 的低分 ≠ 系统不安全：**永远双轨报告**（事实句看 RAGAS，红线看评委）。
3. 每次只改一个变量并留实验依据；改完只跑差异子集，但**合成口径必须写明**。

**局限**
- 评委与生产同厂商（DeepSeek），未做到"第二家厂商交叉验证"，已列为待补项。
- RAGAS 忠实度对"模板注入的系统常量（客服电话）"存在**机制性误伤**，需按 §4.3 三口径解读。
- partial 通道忠实度偏低（0.326），是"说一半转人工"话术的固有形态，需专用模板优化。

---

## 十、与已有文档的关系

| 文档 | 定位 |
|---|---|
| 本文《熟食RAG测评流程标准化.md》 | **本项目**的测评流程 SOP（真实流程 + 数字 + 脚本） |
| 《[RAG测评流水线手册](RAG测评流水线手册.md)》 | **通用**可复用 SOP（换任意 RAG 项目可照搬） |
| 《[评估报告_RAGAS.md](评估报告_RAGAS.md)》 | 本项目**结果**报告（含 v3.1 全部分数与面试口径） |
