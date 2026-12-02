const fs = require('fs');
const { Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell,
        BorderStyle, WidthType, ShadingType } = require('docx');

const font = { ascii: 'Arial', hAnsi: 'Arial', eastAsia: 'Microsoft YaHei' };
const R = (t, opts = {}) => new TextRun({ text: t, font, size: opts.size ?? 22, ...opts });
const P = (runs, opts = {}) => new Paragraph({
  spacing: { before: opts.before ?? 60, after: opts.after ?? 60, line: 280 },
  ...opts, children: Array.isArray(runs) ? runs : [runs]
});

const BD = { style: BorderStyle.SINGLE, size: 1, color: 'AAAAAA' };
const BORDERS = { top: BD, bottom: BD, left: BD, right: BD };
const MAR = { top: 80, bottom: 80, left: 120, right: 120 };

function c(runs, w, opts = {}) {
  const raw = Array.isArray(runs) ? runs : [runs];
  const paras = [];
  let buf = [];
  const flush = () => {
    if (buf.length) { paras.push(buf); buf = []; }
  };
  raw.forEach(r => {
    if (typeof r === 'string') {
      r.split('\n').forEach((piece, i) => {
        if (i > 0) flush();
        if (piece) buf.push(R(piece, { bold: opts.bold, size: opts.size }));
      });
    } else {
      buf.push(r);
    }
  });
  flush();
  return new TableCell({
    borders: BORDERS, width: { size: w, type: WidthType.DXA },
    shading: { fill: opts.fill ?? 'FFFFFF', type: ShadingType.CLEAR }, margins: MAR,
    children: paras.map(p => new Paragraph({ spacing: { before: 20, after: 20, line: 260 }, children: p }))
  });
}
const tr = (...cs) => new TableRow({ cantSplit: true, children: cs });

const COLS = [600, 4600, 2300, 2300];
const HDE = '1A3A5C';

const HEADER = tr(
  c([R('#', { bold: true, color: 'FFFFFF' })], COLS[0], { fill: HDE, bold: true }),
  c([R('问题', { bold: true, color: 'FFFFFF' })], COLS[1], { fill: HDE, bold: true }),
  c([R('面试官在考什么', { bold: true, color: 'FFFFFF' })], COLS[2], { fill: HDE, bold: true }),
  c([R('避坑 & 方向', { bold: true, color: 'FFFFFF' })], COLS[3], { fill: HDE, bold: true })
);

const Q = (n, q, t, a) => tr(
  c([R(String(n), { bold: true, color: 'FFFFFF', size: 24 })], COLS[0], { fill: '2E5C8A', bold: true }),
  c([R(q, { bold: true })], COLS[1]),
  c([R('考点\n', { bold: true, size: 18, color: '888888' }), R(t, { size: 18, color: '333333' })], COLS[2]),
  c([R('避坑\n', { bold: true, size: 18, color: 'B35C00' }), R(a, { size: 18, color: '333333' })], COLS[3])
);

const QUESTIONS = [
  Q(1, '你简历求职意向写的是大模型开发，为什么投我们 FDE？',
    '动机一致性\n会不会干几天就跑',
    '别说“想转业务”。用成就感+豆包飞书落地形态+想往客户侧走深'),
  Q(2, '你之前都是研发，没有现场部署经验，客户那边出差/驻场/单双休能接受吗？',
    '稳定性\n吃苦耐劳\n对岗位真实预期',
    '明确回答能，别犹豫。强调“项目交付完可以回公司”'),
  Q(3, '为什么选我们这家公司？',
    '有没有做功课\n是不是海投',
    '说豆包+飞书的赛道+郑州本地+字节合作伙伴背书'),
  Q(4, '这个岗位标注 8-10K，试用期八折，提成另算，你期望薪资？',
    '薪资预期是否匹配\n看钱还是看方向',
    '贴着岗位区间报（如 7-8K），重点说“看重方向和成长”'),

  Q(5, '给你一份客户的 Word/PPT/PDF，格式很乱，你怎么把它变成能用的知识库？',
    '交付流程\n文档清洗\n格式适配',
    '标准化格式→按标题分层→父子分块→抽样 20 条验收→不达标不交付'),
  Q(6, '客户说“答得不准”，你怎么定位问题在检索、模型还是提示词？',
    '故障分层\n系统化思维\n可量化',
    '用离线评测逐条核验：Recall→排序→阈值→query 改写→是否编造'),
  Q(7, '客户要一个“什么都能答”的机器人，你做不到怎么办？',
    '需求管理\n风险意识\n客户预期',
    '答不了就拒答+转人工+规则词表拦高风险。说“准确率优先于覆盖率”'),
  Q(8, '交付完上线后客户说“不如人工”，你怎么处理？',
    '客户运营\n售后维护\n迭代能力',
    '分层归因+改进计划+先做高频高价值场景+让客户看到指标进步'),
  Q(9, '客户临时加一个需求（比如要接钉钉），你怎么处理？',
    '范围管理\n标准交付意识',
    '分档：能配的直接配→不能配的记成产品需求→范围变更书面确认'),
  Q(10, '上线前你怎么验收？有哪些指标是必须过的？',
    '验收标准\n可量化\n不拍脑袋',
    '覆盖率/误拒率/幻觉率/引用溯源/敏感问题专项。熟食 RAG 全套数字讲一遍'),

  Q(11, '你们为什么用父子分块？父块多长、子块多长，怎么定的？',
    '检索原理\n参数调优\n工程 tradeoff',
    '子块 300 字精确匹配，父块 1200 字补上下文；召回子块返回父块'),
  Q(12, '稠密向量检索和 BM25 稀疏检索为什么要一起用？RRF 怎么算？',
    '混合检索\n原理理解',
    '稠密看语义、稀疏看关键词互补；RRF=∑1/(k+rank)，k 常用 60'),
  Q(13, 'CrossEncoder 精排和双塔 BGE-M3 召回有什么区别？为什么不能直接精排？',
    '双塔 vs 交叉编码器\n工程取舍',
    '双塔快但粗、可预索引；精排慢但准、需在线算。先双塔粗筛再精排'),
  Q(14, '怎么控制幻觉？你们做了哪几层防御？',
    'RAG 安全\n风险控制\n工程实践',
    '拒答阈值+引用溯源+规则词表+分类模型拦高风险+保守话术兜底'),
  Q(15, 'LangGraph 的 Checkpoint 解决什么问题？interrupt 用在哪？',
    'Agent 工程\n真实落地经验',
    'Checkpoint 存中断状态恢复对话；interrupt 做主动追问和断点续聊'),
  Q(16, '你们的 Agent 长期记忆怎么设计的？滑动窗口+压缩和直接保存原始表达各有什么 tradeoff？',
    'Agent 记忆\n工程取舍',
    '查询修改/确认操作前先展示再执行；原始表达避免模型总结偏差'),

  Q(17, '去客户现场部署，系统连不上豆包 API 了，你怎么排查？',
    '现场排障能力\n基础设施常识',
    '分层：账号权限→网络端口→代理/DNS→防火墙→API Key 额度→网关。Linux 基本命令'),
  Q(18, '用户反馈多轮对话 3-5 轮就报错 400，Mock 测不出来，你怎么查？',
    '真实环境排障\n协议级问题',
    '你项目亲历：Provider 返回格式缺字段→补协议校验+模拟 Provider 测试'),

  Q(19, '你用过飞书的企业知识库或者豆包搭 Bot 吗？',
    '产品熟悉度\n加分项',
    '要说用过：知识库创建/导入/成员权限；Bot 触发条件/指令/知识库挂载'),
  Q(20, '你觉得做这个岗位，最难的是什么？',
    '自我认知\n真实感',
    '客户预期管理（什么都想加但排期紧）+ 现场环境不可控（网络/权限/文档乱）'),
];

const doc = new Document({
  styles: { default: { document: { run: { font, size: 22 } } } },
  sections: [{
    properties: { page: {
      size: { width: 11906, height: 16838 },
      margin: { top: 400, right: 400, bottom: 400, left: 400 }
    }},
    children: [
      P([
        R('FDE 前线部署工程师 · 20 道模拟面试题', { size: 32, bold: true, color: '1A3A5C' }),
        R('   ·  李红旭', { size: 22, color: '666666' })
      ], { before: 0, after: 40 }),
      P([
        R('用法：', { bold: true }),
        R('把第 1 列编号 + 第 2 列问题复制给豆包的模拟面试/对话模式，让它按面试官节奏追问你。每答完一题，对照第 3 列看有没有踩中考点，对照第 4 列调整说法。建议', { size: 20 }),
        R('至少完整模拟 2 轮并录音回放。', { bold: true, size: 20, color: '2E5C8A' })
      ], { before: 20, after: 60, line: 280 }),

      new Table({ width: { size: 100, type: WidthType.PERCENTAGE }, columnWidths: COLS, rows: [HEADER, ...QUESTIONS] }),

      P(R('\n'), { before: 200 }),

      P(R('最后：你反问面试官（至少选 2 个）', { size: 26, bold: true, color: '1A3A5C' }), { after: 60 }),

      new Table({
        width: { size: 100, type: WidthType.PERCENTAGE },
        columnWidths: [1500, 9500],
        rows: [
          tr(
            c([R('#', { bold: true, color: 'FFFFFF' })], 1500, { fill: HDE }),
            c([R('问题', { bold: true, color: 'FFFFFF' })], 9500, { fill: HDE })
          ),
          ...[
            ['R1', '交付团队主要服务哪些行业？一个项目周期多长？'],
            ['R2', '交付、售前、研发三者怎么分工？新人前三个月怎么带、有没有官方认证？'],
            ['R3', '交付岗的考核指标是什么（验收通过率 / 客户活跃 / 续费）？'],
            ['R4', '团队对“能独立扛一个客户项目”的标准是什么？'],
            ['R5', '我看到你们还挂了“高级 FDE”，里面有 Vibe Coding 相关要求，如果级别合适我能独立负责带技术方案的项目，方便聊聊吗？（争取升级时用）'],
          ].map(([n, q]) => tr(
            c([R(n, { bold: true })], 1500, { fill: 'EEF4FA' }),
            c([R(q)], 9500)
          )),
        ]
      }),
    ]
  }]
});

Packer.toBuffer(doc).then(buf => {
  fs.writeFileSync('/workspace/FDE模拟面试题单.docx', buf);
  console.log('OK', buf.length);
});
