const fs = require('fs');
const { Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell,
        AlignmentType, BorderStyle, WidthType, ShadingType, LevelFormat,
        PageBreak, Footer, PageNumber } = require('docx');

const font = { ascii: 'Arial', hAnsi: 'Arial', eastAsia: 'Microsoft YaHei' };
const BODY = 20;
const SMALL = 18;
const BD = { style: BorderStyle.SINGLE, size: 1, color: 'C8D4E0' };
const BORDERS = { top: BD, bottom: BD, left: BD, right: BD };
const MAR = { top: 60, bottom: 60, left: 110, right: 110 };
const BLUE = '2E5C8A';
const DARK = '1A3A5C';
const LIGHT = 'EEF4FA';

const T = (text, opts = {}) => new TextRun({ text, font, size: opts.size ?? BODY, bold: opts.bold, color: opts.color, italics: opts.italics });
const P = (children, opts = {}) => new Paragraph({
  spacing: { before: opts.before ?? 40, after: opts.after ?? 40, line: opts.line ?? 265 },
  alignment: opts.align ?? AlignmentType.LEFT,
  children: Array.isArray(children) ? children : [children],
});
const H1 = (t) => new Paragraph({
  spacing: { before: 180, after: 80 },
  shading: { type: ShadingType.CLEAR, fill: BLUE },
  children: [new TextRun({ text: '  ' + t, font, size: 26, bold: true, color: 'FFFFFF' })],
});
const H2 = (t) => new Paragraph({
  spacing: { before: 120, after: 50 },
  children: [new TextRun({ text: t, font, size: 22, bold: true, color: DARK })],
});
const B = (t, size = BODY) => new Paragraph({
  numbering: { reference: 'bullets', level: 0 },
  spacing: { before: 20, after: 20, line: 260 },
  children: [T(t, { size })],
});
const N = (t, size = BODY) => new Paragraph({
  numbering: { reference: 'nums', level: 0 },
  spacing: { before: 20, after: 20, line: 260 },
  children: [T(t, { size })],
});
const N2 = (t, size = BODY) => new Paragraph({
  numbering: { reference: 'nums2', level: 0 },
  spacing: { before: 20, after: 20, line: 260 },
  children: [T(t, { size })],
});
const QUOTE = (t) => new Paragraph({
  spacing: { before: 50, after: 50, line: 265 },
  indent: { left: 300 },
  border: { left: { style: BorderStyle.SINGLE, size: 12, color: 'A8C4DE', space: 8 } },
  children: [T(t)],
});

function hc(t, w) {
  return new TableCell({
    borders: BORDERS, width: { size: w, type: WidthType.DXA },
    shading: { fill: BLUE, type: ShadingType.CLEAR }, margins: MAR,
    children: [new Paragraph({ spacing: { before: 20, after: 20 }, children: [T(t, { size: SMALL, bold: true, color: 'FFFFFF' })] })],
  });
}
function c(content, w, opts = {}) {
  const arr = Array.isArray(content) ? content : [content];
  const runs = arr.map(x => typeof x === 'string' ? T(x, { size: opts.size ?? SMALL, bold: opts.bold }) : x);
  return new TableCell({
    borders: BORDERS, width: { size: w, type: WidthType.DXA },
    shading: { fill: opts.fill ?? 'FFFFFF', type: ShadingType.CLEAR }, margins: MAR,
    children: [new Paragraph({ spacing: { before: 20, after: 20, line: 250 }, children: runs })],
  });
}
const TR = (...cells) => new TableRow({ cantSplit: true, children: cells });
const TRH = (...cells) => new TableRow({ cantSplit: true, tableHeader: true, children: cells });
const TB = (cols, rows) => new Table({ width: { size: 100, type: WidthType.PERCENTAGE }, columnWidths: cols, rows });

// ===== 第 1 页：速查 =====
const page1 = [
  P([
    T('FDE 现场部署工程师 · 面试速查', { size: 34, bold: true, color: BLUE }),
    T('    李红旭 · 12/05 周六 10:00', { size: 18, color: '777777' }),
  ], { align: AlignmentType.CENTER, before: 0, after: 40 }),

  H1('一、90 秒自我介绍'),
  P([T('面试官好，我叫李红旭，华北水利水电大学计算机本科。过去两年主要做企业知识库和 AI 助手落地项目，和这个岗位核心工作是一条线。讲三点：', { size: SMALL })]),
  P([T('① 企业知识库我从头到尾做过：', { size: SMALL, bold: true }), T('两个 ToB 知识问答，文档整理→分块→混合检索→重排→拒答全链路负责。', { size: SMALL })]),
  P([T('② 我不只看跑通，我看跑得准：', { size: SMALL, bold: true }), T('Recall@6 0.956、覆盖率 68.9%→96.7%、误拒 30→4、幻觉 6.4% 的离线评测。', { size: SMALL })]),
  P([T('③ 现场排障有方法论：', { size: SMALL, bold: true }), T('账号权限/网络/文档格式/模型效果分层排查，处理过真实环境才出现的多轮 400 错误。', { size: SMALL })]),
  P([T('转交付原因：', { size: SMALL, bold: true }), T('成就感来自把东西真正装进客户业务。豆包+飞书是企业 AI 最容易落地的形态，我想往客户侧走深。现场/培训/文档/验收我都能接受。', { size: SMALL })]),

  H1('二、JD → 我的证据'),
  TB([4000, 7106], [
    TRH(hc('岗位职责', 4000), hc('我的证据', 7106)),
    TR(c('现场部署·调试·交付', 4000, { bold: true, fill: LIGHT }), c('熟食 RAG 从 0 到 1 交付，含门店试点、培训、验收、维护', 7106)),
    TR(c('搭建企业知识库', 4000, { bold: true, fill: LIGHT }), c('文档清洗→父子分块→BGE-M3 双向量→pgvector+BM25→RRF→精排→阈值拒答→引用溯源', 7106)),
    TR(c('配置 AI 流程·调优', 4000, { bold: true, fill: LIGHT }), c('LangGraph 编排 + 34 个业务工具 + 审核节点 + FAQ 前置短路', 7106)),
    TR(c('排查检索·格式适配', 4000, { bold: true, fill: LIGHT }), c('标题切分、父块补上下文、Query 改写但答案以原问题为准、评测逐条核验', 7106)),
    TR(c('行业方案·培训·验收', 4000, { bold: true, fill: LIGHT }), c('熟食连锁 + 食品数据治理，懂业务口径，能和 IT/业务对话', 7106)),
  ]),

  H1('三、三个故事（各 1 分钟）'),
  P([T('① 需求梳理：', { size: SMALL, bold: true }), T('拉 3 个月群聊→聚类→六成是产品/价格/食安→定“准确率优先，答不了就拒答”→覆盖率 68.9%→96.7%。', { size: SMALL })]),
  P([T('② 门店部署：', { size: SMALL, bold: true }), T('跑 3 家店→发现店长用语音、只有手机→定手机+群机器人入口→现场试跑当天就暴露“隔夜”问题→补 FAQ。', { size: SMALL })]),
  P([T('③ 线上 400 排查：', { size: SMALL, bold: true }), T('Mock 全过、真实环境每 3-5 轮报错→分层排除→Provider 缺字段→补协议校验+模拟测试。', { size: SMALL })]),

  H1('四、关键数字'),
  TB([3000, 4053, 4053], [
    TRH(hc('指标', 3000), hc('熟食 RAG', 4053), hc('健身 RAG', 4053)),
    TR(c('Recall@6', 3000, { bold: true, fill: LIGHT }), c('—', 4053), c('0.956', 4053)),
    TR(c('回答覆盖率', 3000, { bold: true, fill: LIGHT }), c('68.9% → 96.7%', 4053), c('—', 4053)),
    TR(c('误拒样本', 3000, { bold: true, fill: LIGHT }), c('30 → 4', 4053), c('—', 4053)),
    TR(c('幻觉率 / 支撑率', 3000, { bold: true, fill: LIGHT }), c('6.4% / 93.3%', 4053), c('溯源 91→86', 4053)),
  ]),

  H1('五、反问（选 2 个）'),
  B('交付团队主要服务哪些行业？一个项目周期多长？', SMALL),
  B('交付、售前、研发怎么分工？新人前三个月怎么带？', SMALL),
  B('交付岗的考核指标是什么（验收通过率 / 客户活跃 / 续费）？', SMALL),
  B('团队对“能独立扛一个客户项目”的标准是什么？', SMALL),

  H1('六、临走前 30 秒自检'),
  P([T('公司全称说对了吗？', { size: SMALL, bold: true }), T('  ▢    ', { size: SMALL }), T('“现场部署”讲够 3 分钟了吗？', { size: SMALL, bold: true }), T('  ▢', { size: SMALL })]),
  P([T('能接受驻场/单双休，说出口了吗？', { size: SMALL, bold: true }), T('  ▢    ', { size: SMALL }), T('薪资报的是 7-8K 区间吗？', { size: SMALL, bold: true }), T('  ▢', { size: SMALL })]),
];

// ===== 正文 =====
const body = [
  new Paragraph({ children: [new PageBreak()] }),

  H1('一、面试基本信息与策略'),
  TB([2400, 8706], [
    TRH(hc('项目', 2400), hc('内容', 8706)),
    TR(c('时间', 2400, { bold: true, fill: LIGHT }), c('2026-12-05（周六）10:00，提前 15 分钟到', 8706)),
    TR(c('公司', 2400, { bold: true, fill: LIGHT }), c('以招聘 App 显示为准（录音识别为“木糖技术”，截图显示“牧牧技术”，进场前核对全称）', 8706)),
    TR(c('岗位', 2400, { bold: true, fill: LIGHT }), c('豆包 / 飞书企业版现场部署，本质是 FDE（前沿部署工程师）', 8706)),
    TR(c('轮次', 2400, { bold: true, fill: LIGHT }), c('大概率一轮定结果', 8706)),
    TR(c('薪资', 2400, { bold: true, fill: LIGHT }), c('标 8–10K，实际可能 7–8K；高级 FDE 标 12–15K（虚标概率高）', 8706)),
  ]),

  H2('三条策略'),
  N('不主动争高级岗。等他问“你有什么想问的”，再提“还看到高级 FDE 的 JD，里面要求 Vibe Coding，我这两年的项目都是这么做的”。'),
  N('薪资贴区间报 7–8K，别锚 12–15K。先拿 offer，再谈级别。'),
  N('面试官懂技术就讲架构，不懂技术就讲客户价值：客户愿不愿意用、出错怎么办、能不能培训到位。原型照样拿出来。'),

  H2('三条红线'),
  B('不改简历时间、不虚构工作年限。这个岗位要驻场，入职查社保和背调，穿帮代价远大于收益。'),
  B('不虚构没去过的门店。真去过几家说几家，面试官一句“哪家店、几个人”就能问穿。'),
  B('不说“这只是过渡工作”。小公司最怕招来人两个月就跑。'),

  H1('二、自我介绍（完整版，背到能脱口而出）'),
  QUOTE('面试官好，我叫李红旭，华北水利水电大学计算机科学与技术本科。过去两年主要做企业知识库和 AI 助手这类落地项目，和这个岗位的核心工作是一条线。'),
  QUOTE('我讲三点。第一，企业知识库我从头到尾做过。两个 ToB 的知识问答系统，从客户文档整理、格式清洗、分块策略，到混合检索、重排、置信度阈值、答不了就拒答，整条链路都是我负责的。踩的坑很具体：标题层级乱、子块切断上下文、客户问法和文档用词对不上。'),
  QUOTE('第二，我不只看“跑通”，我看“跑得准”。我给知识库搭了离线评测：214 道题、标了标准来源块，用 Recall@6、拒答率、幻觉率、事实支撑率去量化。指南类问题 Recall@6 做到 0.956，有个项目回答覆盖率从 68.9% 提到 96.7%，误拒从 30 题降到 4 题。客户说“答得不准”的时候，我能拿数据说清是检索没召回，还是模型没依据，而不是靠感觉调提示词。'),
  QUOTE('第三，我做过流程配置和现场排障。用 LangGraph 配多助手编排、工具调用和业务规则审核；也处理过只有真实模型环境才暴露的多轮对话 400 错误。'),
  QUOTE('至于为什么从研发转交付：我最有成就感的不是指标再提一个点，而是把一套东西真正装进客户业务里、让一线愿意用。豆包加飞书这个组合，是我认为企业 AI 最容易真正落地的形态。现场、培训、文档、验收我都能接受。'),

  H1('三、核心故事：我怎么做门店现场部署'),
  P([T('这是这次面试的重头戏。区别只在一句话：', { size: BODY }), T('不要讲成“我做了个项目”，要讲成“我完成了一次交付”', { size: BODY, bold: true }), T('。交付的标志是：有人用、有培训、有验收、上线后有人负责。', { size: BODY })]),

  H2('30 秒定调（开场先说这段）'),
  QUOTE('这家熟食连锁是我伯父的，但我是按外部实施方的方式做的：先跟他对齐目标和验收标准，再进场。门店和加盟商每天在群里问保质期、能不能隔夜卖、加盟政策，店长口径不一致，答错还有食安风险。我从需求调研、知识库搭建，到门店试点、店长培训、验收，完整交付了一套问答系统。上线后，重复性的咨询基本不用再问人了。'),

  H2('五段式（按顺序讲，每段 40 秒）'),
  P([T('① 先定边界。', { size: BODY, bold: true }), T('我先跟他把两件事说清楚：验收标准是什么，哪些问题必须问人。这样我才有交付边界，不然家里的事很容易做成“帮忙”，做不完也没人说清。', { size: BODY })]),
  P([T('② 上线前先下店，不先写代码。', { size: BODY, bold: true }), T('我跑了 3 家门店。上午在店里看客流，下午跟店长聊。发现三件事：问得最多的是保质期和能不能隔夜卖，不是促销政策；店长大多四五十岁，不太会打字，主要用语音；门店只有一台收银电脑，没有单独工位。这三点直接决定了方案：知识库优先做食安和产品信息，入口做手机端和群机器人，不做需要电脑操作的复杂界面。', { size: BODY })]),
  P([T('③ 把乱文档做成知识库。', { size: BODY, bold: true }), T('他们给我的资料是纸质手册拍照、扫描 PDF、群里的通知截图，格式很乱。我先统一成可检索的文本，按产品、价格、食安、加盟四类分开；再按标题切分，做父子块。价格和食安单独加规则校验，因为这两类答错要担责任。', { size: BODY })]),
  P([T('④ 现场装、配、试跑。', { size: BODY, bold: true }), T('部署那天我在总店待了一整天。先处理账号和权限：总部、直营店、加盟商看到的内容不一样，加盟商只能看自己区域的政策。然后把机器人拉进门店群，设成 @ 触发。中午让店长自己上手问，我在旁边记。第一天就暴露了问题：有人问“这昨天没卖完今天还能卖吗”，系统答的是保质期，没答到“隔夜”。我当场把这类问法补进 FAQ 和同义词表。', { size: BODY })]),
  P([T('⑤ 培训、验收、售后。', { size: BODY, bold: true }), T('培训我不讲技术，只讲三件事：什么问题该问它、什么问题必须问人、答错了怎么反馈。做了一页操作卡贴在收银台。验收的题是我自己出的，从真实群聊里抽了 100 多个问题，看答对率和拒答是否合理。上线后每周看一次没答上的问题，补知识库。一个月后，重复性问题基本不需要人工了。', { size: BODY })]),

  H2('必须能随口说出的三个细节'),
  P([T('面试官判断真假不看逻辑，看细节。这三个你至少要准备到能脱口而出。', { size: BODY })]),
  TB([2200, 8906], [
    TRH(hc('细节', 2200), hc('你要准备的内容', 8906)),
    TR(c('门店长什么样', 2200, { bold: true, fill: LIGHT }), c('几家店、每店几个人、店长年龄大概、有什么设备（收银机还是手机）', 8906)),
    TR(c('你到店干了什么', 2200, { bold: true, fill: LIGHT }), c('几点到、待了多久、上午看什么、下午做什么、谁陪你、中午在哪试', 8906)),
    TR(c('最大的一次阻力', 2200, { bold: true, fill: LIGHT }), c('谁不愿意用、为什么、你怎么解决的。别说“没有阻力”，会被认为在背稿', 8906)),
  ]),

  H2('这六个追问，逐个准备好'),
  TB([5000, 6106], [
    TRH(hc('追问', 5000), hc('答法', 6106)),
    TR(c('你伯父的公司，这算实习还是工作？', 5000, { bold: true, fill: LIGHT }), c('“我是以工程师身份在那边做了一年多，不是帮忙性质，有明确需求和验收。”', 6106)),
    TR(c('为什么不让伯父直接买现成产品？', 5000, { bold: true, fill: LIGHT }), c('“现成产品解决不了他们的行业口径和价格政策，当时也没预算。我先用最小方案验证，跑通再谈扩展。”', 6106)),
    TR(c('店长不愿意用怎么办？', 5000, { bold: true, fill: LIGHT }), c('“先解决他最烦的那件事。挑被重复问题烦得最多的店长做种子用户，他在群里说好，其他人就跟上了。”', 6106)),
    TR(c('门店网络差怎么办？', 5000, { bold: true, fill: LIGHT }), c('“入口放手机和群里，弱网也能用；高频问题走 FAQ 短路，不依赖大模型实时生成。”', 6106)),
    TR(c('答错造成损失谁负责？', 5000, { bold: true, fill: LIGHT }), c('“高风险问题强制转人工，答案带出处可追溯，食安类不允许模型自由发挥。”', 6106)),
    TR(c('重做一次你会改什么？', 5000, { bold: true, fill: LIGHT }), c('“先在一个店试点再全量铺；先定验收标准再动手。”', 6106)),
  ]),

  H1('四、产品体验：飞书 / 豆包怎么讲'),
  H2('面试前必须动手做完的 4 件事'),
  N2('飞书「更多 → 知识库 → 新建」，传 3–5 份文档，看看导入后怎么分章节。'),
  N2('设一次成员权限，理解“总部 / 门店 / 加盟商看到的内容不一样”怎么配。'),
  N2('把机器人拉进一个群，设 @ 触发，问一个文档里有的问题。'),
  N2('再问一个文档里没有的问题，看它怎么处理（答不上来、转人工、还是瞎编）。'),

  H2('如果被问“你用过飞书建知识库吗”，这样答'),
  QUOTE('我自己搭过一个。上传文档之后它会自动切分，回答的时候上面会列出命中的参考资料，点开能看到原始文档——这个引用溯源能力，和我之前做的熟食 RAG 是同一个东西。我印象比较深的是它会把“答案”和“依据”分开呈现，客户最认这个，因为能核对。'),

  H2('面试官顺着截图问的三个产品级问题'),
  TB([4200, 6906], [
    TRH(hc('问题', 4200), hc('答法', 6906)),
    TR(c('为什么检索 7 条，不是 5 条或 10 条？', 4200, { bold: true, fill: LIGHT }), c('“召回是 top-k，k 是 tradeoff：太少漏信息，太多分散模型注意力。我项目里 k=6，Recall@6 0.956。”', 6906)),
    TR(c('这 7 条的顺序怎么排的？', 4200, { bold: true, fill: LIGHT }), c('“先稠密+稀疏混合召回，用 RRF 合并，再用 CrossEncoder 精排。精排准但慢，所以先粗筛。”', 6906)),
    TR(c('答案里的“知识库”蓝色标签是什么？', 4200, { bold: true, fill: LIGHT }), c('“引用标记，点开能定位原文。作用就是防止编造，也方便客户核对。”', 6906)),
  ]),

  H1('五、技术复习：只准备会被问到的'),
  H2('RAG 一句话链路（能白板画出来）'),
  P([T('文档解析 → 清洗 → 切分（父子块）→ BGE-M3 出稠密向量 + 稀疏权重 → pgvector 语义召回 + BM25 关键词召回 → RRF 合并 → CrossEncoder 精排 → 置信度阈值 → 生成 → 引用溯源 → 离线评测。', { size: BODY })]),

  H2('八个必答问题（答案要点）'),
  TB([4800, 6306], [
    TRH(hc('问题', 4800), hc('要点', 6306)),
    TR(c('为什么用父子分块？', 4800, { bold: true, fill: LIGHT }), c('子块 300 字负责精确匹配，父块 1200 字补上下文；召回子块、返回父块。', 6306)),
    TR(c('为什么稠密 + 稀疏一起用？', 4800, { bold: true, fill: LIGHT }), c('稠密看语义（同义改写），稀疏看关键词（型号、专有名词），互补。', 6306)),
    TR(c('RRF 怎么算？', 4800, { bold: true, fill: LIGHT }), c('按排名融合，score = Σ 1/(k + rank)，k 常用 60，不需要归一化分数。', 6306)),
    TR(c('CrossEncoder 和双塔区别？', 4800, { bold: true, fill: LIGHT }), c('双塔分别编码、可预索引、快但粗；CrossEncoder 拼一起打分、准但慢，只能小候选集上用。', 6306)),
    TR(c('检索不准怎么定位？', 4800, { bold: true, fill: LIGHT }), c('召回够不够（Recall@K）→排序对不对（MRR/Hit）→阈值卡没卡住→查询改写是否带偏。', 6306)),
    TR(c('怎么控幻觉？', 4800, { bold: true, fill: LIGHT }), c('拒答阈值 + 引用溯源 + 规则词表 + 分类模型拦高风险 + 保守话术兜底。', 6306)),
    TR(c('LangGraph 的 Checkpoint 干什么？', 4800, { bold: true, fill: LIGHT }), c('把每步状态持久化，支持断点续聊、中断恢复、人工介入后继续跑。', 6306)),
    TR(c('长期记忆怎么设计？', 4800, { bold: true, fill: LIGHT }), c('短期用滑动窗口+摘要压缩，长期存用户画像和原始表达；原始表达避免模型总结偏差。', 6306)),
  ]),

  H1('六、安全与合规（ToB 必问，别答不上来）'),
  TB([3800, 7306], [
    TRH(hc('客户会问', 3800), hc('你怎么答', 7306)),
    TR(c('数据会不会被拿去训练？', 3800, { bold: true, fill: LIGHT }), c('“企业版默认不用于训练，具体以合同和产品条款为准，我确认后给您书面答复。”不确定就别硬答。', 7306)),
    TR(c('能不能私有化部署？', 3800, { bold: true, fill: LIGHT }), c('“有 SaaS、专属实例、私有化几种形态，差别在数据边界、成本和运维责任，我按您的合规要求出方案。”', 7306)),
    TR(c('权限怎么控？', 3800, { bold: true, fill: LIGHT }), c('“按组织和角色分，知识库级别控制可见范围；加盟商只能看自己区域的政策和价格。”', 7306)),
    TR(c('答错了造成损失谁负责？', 3800, { bold: true, fill: LIGHT }), c('“高风险场景不让模型自由发挥：规则拦截 + 强制转人工 + 答案带出处可追溯。”', 7306)),
  ]),

  H1('七、20 道高频追问（一页速查）'),
  TB([600, 5200, 5306], [
    TRH(hc('#', 600), hc('问题', 5200), hc('一句话答法', 5306)),
    TR(c('1', 600, { bold: true, fill: LIGHT }), c('为什么投 FDE？', 5200), c('成就感在落地，不在调指标；想往客户侧走深', 5306)),
    TR(c('2', 600, { bold: true, fill: LIGHT }), c('没现场经验，能出差驻场吗？', 5200), c('能，明确回答，不犹豫', 5306)),
    TR(c('3', 600, { bold: true, fill: LIGHT }), c('为什么选我们公司？', 5200), c('豆包+飞书赛道 + 本地 + 字节合作伙伴', 5306)),
    TR(c('4', 600, { bold: true, fill: LIGHT }), c('期望薪资？', 5200), c('贴区间 7–8K，讲看重方向', 5306)),
    TR(c('5', 600, { bold: true, fill: LIGHT }), c('客户文档很乱怎么办？', 5200), c('标准化→分层→父子分块→抽 20 条验收', 5306)),
    TR(c('6', 600, { bold: true, fill: LIGHT }), c('答得不准，问题在哪？', 5200), c('召回→排序→阈值→改写，四层定位', 5306)),
    TR(c('7', 600, { bold: true, fill: LIGHT }), c('客户要“什么都能答”？', 5200), c('准确率优先，答不了就拒答转人工', 5306)),
    TR(c('8', 600, { bold: true, fill: LIGHT }), c('客户说不如人工？', 5200), c('分层归因 + 改进计划 + 先做高频场景', 5306)),
    TR(c('9', 600, { bold: true, fill: LIGHT }), c('临时加需求？', 5200), c('能配就配，不能配记产品需求，变更书面确认', 5306)),
    TR(c('10', 600, { bold: true, fill: LIGHT }), c('上线怎么验收？', 5200), c('覆盖率/误拒/幻觉/溯源/敏感专项', 5306)),
    TR(c('11', 600, { bold: true, fill: LIGHT }), c('父子块怎么定长度？', 5200), c('子 300 父 1200，按文档结构和问答实测调', 5306)),
    TR(c('12', 600, { bold: true, fill: LIGHT }), c('稠密+稀疏为什么一起用？', 5200), c('语义 + 关键词互补，RRF 融合', 5306)),
    TR(c('13', 600, { bold: true, fill: LIGHT }), c('精排和召回区别？', 5200), c('双塔快而粗，交叉编码器准而慢', 5306)),
    TR(c('14', 600, { bold: true, fill: LIGHT }), c('怎么控幻觉？', 5200), c('阈值+溯源+规则+分类拦截+兜底', 5306)),
    TR(c('15', 600, { bold: true, fill: LIGHT }), c('Checkpoint 干什么？', 5200), c('持久化状态，断点续聊、人工介入', 5306)),
    TR(c('16', 600, { bold: true, fill: LIGHT }), c('长期记忆怎么设计？', 5200), c('窗口+摘要压缩，长期存原始表达', 5306)),
    TR(c('17', 600, { bold: true, fill: LIGHT }), c('现场连不上 API 怎么查？', 5200), c('权限→网络→代理→防火墙→Key 额度→网关', 5306)),
    TR(c('18', 600, { bold: true, fill: LIGHT }), c('400 错误 Mock 测不出？', 5200), c('协议级校验 + 模拟 Provider', 5306)),
    TR(c('19', 600, { bold: true, fill: LIGHT }), c('用过飞书/豆包搭 Bot 吗？', 5200), c('搭过，讲知识库+群机器人+权限', 5306)),
    TR(c('20', 600, { bold: true, fill: LIGHT }), c('这岗位最难的是什么？', 5200), c('客户预期管理 + 现场环境不可控', 5306)),
  ]),

  H1('八、面试当天'),
  H2('带什么'),
  B('简历 2 份（纸质）、身份证、手机充满电、充电宝'),
  B('演示设备：笔记本（借的也行）或手机能打开 demo；提前测好网络'),
  B('一页纸：本速查卡第 1 页（打印出来放口袋）'),
  H2('时间线'),
  B('提前 90 分钟起床，过一遍第 1 页，不碰新技术点'),
  B('提前 30 分钟出门，提前 15 分钟到楼下'),
  B('进门前 3 分钟：深呼吸，确认公司全称和面试官称呼'),
  H2('结束时一定要做的两件事'),
  B('问清楚：这个岗位是初级还是高级？后续流程是什么时候给反馈？'),
  B('加 HR 或面试官联系方式，24 小时内发一条感谢信息，补一句“演示的原型可以随时再看”。'),

  H1('九、剩下两天的行动清单'),
  TB([1800, 9306], [
    TRH(hc('时间', 1800), hc('要完成的事', 9306)),
    TR(c('周四', 1800, { bold: true, fill: LIGHT }), c('跑通熟食 RAG 原型（能演示、能溯源、能拒答）；过一遍飞书知识库 + 豆包建 Bot', 9306)),
    TR(c('周五', 1800, { bold: true, fill: LIGHT }), c('豆包模拟面试 2 轮并录音；把“门店部署五段式”和 8 个必答题各讲一遍，标出卡壳处', 9306)),
    TR(c('周六早', 1800, { bold: true, fill: LIGHT }), c('只看第 1 页；核对公司全称和地址；提前 15 分钟到', 9306)),
  ]),
];

const doc = new Document({
  styles: { default: { document: { run: { font, size: BODY } } } },
  numbering: {
    config: [
      { reference: 'bullets', levels: [{ level: 0, format: LevelFormat.BULLET, text: '•', alignment: AlignmentType.LEFT,
        style: { paragraph: { indent: { left: 380, hanging: 240 } } } }] },
      { reference: 'nums', levels: [{ level: 0, format: LevelFormat.DECIMAL, text: '%1.', alignment: AlignmentType.LEFT,
        style: { paragraph: { indent: { left: 420, hanging: 280 } } } }] },
      { reference: 'nums2', levels: [{ level: 0, format: LevelFormat.DECIMAL, text: '%1.', alignment: AlignmentType.LEFT,
        style: { paragraph: { indent: { left: 420, hanging: 280 } } } }] },
    ],
  },
  sections: [{
    properties: { page: {
      size: { width: 11906, height: 16838 },
      margin: { top: 380, right: 400, bottom: 380, left: 400 },
    }},
    footers: {
      default: new Footer({ children: [new Paragraph({
        alignment: AlignmentType.CENTER,
        children: [new TextRun({ text: 'FDE 面试最终稿 · 李红旭 · 第 ', font, size: 16, color: '999999' }),
                   new TextRun({ children: [PageNumber.CURRENT], font, size: 16, color: '999999' }),
                   new TextRun({ text: ' 页', font, size: 16, color: '999999' })],
      })] }),
    },
    children: [...page1, ...body],
  }],
});

Packer.toBuffer(doc).then(buf => {
  fs.writeFileSync('/workspace/FDE面试最终稿.docx', buf);
  console.log('OK', buf.length);
});
