// FDE 面试速查卡 · 一页 A4
const fs = require('fs');
const { Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell,
        AlignmentType, BorderStyle, WidthType, ShadingType } = require('docx');

const font = { ascii: 'Arial', hAnsi: 'Arial', eastAsia: 'Microsoft YaHei' };
const SIZE = 20;
const BORDER = { style: BorderStyle.SINGLE, size: 1, color: 'BBBBBB' };
const BORDERS = { top: BORDER, bottom: BORDER, left: BORDER, right: BORDER };
const MAR = { top: 60, bottom: 60, left: 100, right: 100 };
const CJK = { font, size: SIZE };
const BOLD = { font, size: SIZE, bold: true };
const HEAD = { font, size: 26, bold: true, color: 'FFFFFF' };

const P = (run, opts = {}) => new Paragraph({
  spacing: { before: opts.before ?? 40, after: opts.after ?? 40, line: 260 },
  alignment: opts.align ?? AlignmentType.LEFT,
  ...opts,
  children: Array.isArray(run) ? run : [new TextRun(run)]
});

const H1 = (t) => new Paragraph({
  spacing: { before: 100, after: 40 },
  shading: { type: ShadingType.CLEAR, fill: '2E5C8A' },
  children: [new TextRun({ text: '  ' + t, ...HEAD })]
});

const BL = (t) => new Paragraph({
  spacing: { before: 20, after: 20, line: 260 },
  indent: { left: 360, hanging: 240 },
  children: [new TextRun({ text: t, ...CJK })]
});

function hCell(t, w) {
  return new TableCell({
    borders: BORDERS, width: { size: w, type: WidthType.DXA },
    shading: { fill: '2E5C8A', type: ShadingType.CLEAR }, margins: MAR,
    children: [new Paragraph({ spacing: { before: 20, after: 20 },
      children: [new TextRun({ text: t, font, size: SIZE, bold: true, color: 'FFFFFF' })] })]
  });
}
function cell(runs, w, opts = {}) {
  const rs = (Array.isArray(runs) ? runs : [runs]).map(r =>
    typeof r === 'string' ? new TextRun({ text: r, font, size: SIZE, bold: !!opts.bold, color: opts.color }) : r
  );
  return new TableCell({
    borders: BORDERS, width: { size: w, type: WidthType.DXA },
    shading: { fill: opts.fill ?? 'FFFFFF', type: ShadingType.CLEAR }, margins: MAR,
    children: [new Paragraph({ spacing: { before: 20, after: 20, line: 240 }, children: rs })]
  });
}
const S = (cols, rows) => new Table({
  width: { size: 100, type: WidthType.PERCENTAGE }, columnWidths: cols, rows
});
const TR = (...cells) => new TableRow({ cantSplit: true, children: cells });

const doc = new Document({
  styles: { default: { document: { run: CJK } } },
  sections: [{
    properties: { page: {
      size: { width: 11906, height: 16838 },
      margin: { top: 400, right: 500, bottom: 400, left: 500 }
    }},
    children: [
      // Title
      P([
        new TextRun({ text: 'FDE 前线部署工程师 · 面试速查卡', font, size: 36, bold: true, color: '2E5C8A' }),
        new TextRun({ text: '    李红旭 · 周六 10:00', font, size: 20, color: '888888' })
      ], { align: AlignmentType.CENTER, before: 0, after: 60 }),

      H1('一、90 秒自我介绍（背熟）'),
      P([
        new TextRun({ text: '面试官好，我叫李红旭，华北水利水电大学计算机本科。过去两年主要做企业知识库和 AI 助手落地项目，和这个岗位核心工作是一条线。讲三点：', ...CJK })
      ], { before: 20 }),
      P([
        new TextRun({ text: '① 企业知识库我从头到尾做过：', ...BOLD }),
        new TextRun({ text: '两个 ToB 知识问答，从文档整理→分块→混合检索→重排→拒答，全链路负责，踩过标题乱、块切碎、问法对不上等坑。', ...CJK })
      ], { before: 20 }),
      P([
        new TextRun({ text: '② 我不只看跑通，我看跑得准：', ...BOLD }),
        new TextRun({ text: '有 Recall@6 0.956、覆盖率 68.9%→96.7%、误拒 30→4、幻觉 6.4% 的离线评测。客户说"不准"时我能拿数据说清哪一环出问题。', ...CJK })
      ], { before: 20 }),
      P([
        new TextRun({ text: '③ 现场排障有方法论：', ...BOLD }),
        new TextRun({ text: '账号权限/网络端口/文档格式/模型效果分层排查，处理过真实模型环境才出现的多轮对话 400 错误。', ...CJK })
      ], { before: 20 }),
      P([
        new TextRun({ text: '转交付原因：', ...BOLD }),
        new TextRun({ text: '最有成就感的不是指标再提一点，而是东西真正装进客户业务。豆包+飞书是目前企业 AI 最容易落地的形态，我想往客户侧走深。现场/培训/文档/验收我都能接受。', ...CJK })
      ], { before: 30 }),

      H1('二、JD 岗位职责 → 我的对应证据'),
      S([4600, 5200], [
        TR(hCell('岗位职责', 4600), hCell('我的对应证据', 5200)),
        TR(cell('现场部署·调试·交付', 4600, { bold: true, fill: 'EEF4FA' }),
           cell('熟食 RAG 从 0 到 1 交付给家里的连锁企业，含培训、验收、维护；处理真实模型环境多轮 400 错误', 5200)),
        TR(cell('搭建企业知识库', 4600, { bold: true, fill: 'EEF4FA' }),
           cell('两个 ToB 知识问答，文档清洗→父子分块→BGE-M3 双向量→pgvector+BM25→RRF→CrossEncoder→阈值拒答→引用溯源', 5200)),
        TR(cell('配置 AI 流程·业务模板·调优', 4600, { bold: true, fill: 'EEF4FA' }),
           cell('LangGraph 自绘状态图，34 个业务工具，多助手编排+审核节点+业务规则校验；FAQ 前置短路省 token', 5200)),
        TR(cell('排查检索·格式适配问题', 4600, { bold: true, fill: 'EEF4FA' }),
           cell('Markdown 按标题切分、父子块、清洗规范；Query 改写但答案仍以用户原问题为准；离线评测逐条核验', 5200)),
        TR(cell('行业定制·培训·验收', 4600, { bold: true, fill: 'EEF4FA' }),
           cell('熟食连锁（零售餐饮）+ 食品数据治理（ODS-DWD-DWS），懂业务口径，能跟客户 IT/业务对话', 5200)),
      ]),

      H1('三、3 个核心故事（每段 ≤ 1 分钟）'),
      P([
        new TextRun({ text: '① 熟食 RAG 的需求梳理：', ...BOLD }),
        new TextRun({ text: '拉 3 个月群聊和客服记录→聚类→六成集中在产品/价格/食品安全→定目标"准确率优先，答不了就拒答"→覆盖率 68.9%→96.7%，误拒 30→4。', ...CJK })
      ], { before: 20 }),
      P([
        new TextRun({ text: '② 线上 400 错误排查：', ...BOLD }),
        new TextRun({ text: 'Mock 测全过、真实模型每 3-5 轮就 400→分层排查发现 Provider 返回缺字段→补协议校验+模拟 Provider 测试→稳定。', ...CJK })
      ], { before: 20 }),
      P([
        new TextRun({ text: '③ 检索不准怎么定位：', ...BOLD }),
        new TextRun({ text: '分四层：召回够不够（Recall@K）→排序对不对（MRR/Hit）→阈值卡没卡住→是不是查询改写带偏了。加 gold 来源块核验+claim 级对照，区分"没召回"和"编造"。', ...CJK })
      ], { before: 20 }),

      H1('四、关键数字（随口能说）'),
      S([3000, 2950, 2950, 900], [
        TR(hCell('指标', 3000), hCell('熟食 RAG', 2950), hCell('健身 RAG', 2950), hCell('', 900)),
        TR(cell('召回 Recall@6', 3000, { bold: true, fill: 'EEF4FA' }), cell('—', 2950), cell('0.956', 2950), cell('', 900)),
        TR(cell('回答覆盖率', 3000, { bold: true, fill: 'EEF4FA' }), cell('68.9% → 96.7%', 2950), cell('—', 2950), cell('', 900)),
        TR(cell('误拒样本', 3000, { bold: true, fill: 'EEF4FA' }), cell('30 → 4', 2950), cell('—', 2950), cell('', 900)),
        TR(cell('幻觉率 / 事实支撑率', 3000, { bold: true, fill: 'EEF4FA' }), cell('6.4% / 93.3%', 2950), cell('溯源 91→86 道', 2950), cell('', 900)),
        TR(cell('FAQ 误放行率', 3000, { bold: true, fill: 'EEF4FA' }), cell('40%+ → <4%', 2950), cell('—', 2950), cell('', 900)),
      ]),

      H1('五、反问（至少问 2 个）'),
      BL('① 交付团队主要服务哪些行业？一个项目周期多长？'),
      BL('② 交付、售前、研发怎么分工？新人前三个月怎么带、有没有官方认证？'),
      BL('③ 交付的考核指标是什么（验收通过率 / 客户活跃 / 续费）？'),
      BL('④ 您说偏现场，想听听团队对"能独立扛项目"的标准是什么？'),

      H1('六、必背 6 问（大概率被问）'),
      BL('Q: 为什么从开发转交付？能待多久？ → 成就感+豆包飞书落地+现场/培训/验收我都能接受'),
      BL('Q: 检索不准哪出问题？ → 召回→排序→阈值→查询改写，用离线评测逐条核验'),
      BL('Q: 文档乱怎么办？ → 标准化→父子分块→抽样 20 条验收→不达标不交付'),
      BL('Q: 怎么控制幻觉？ → 拒答阈值+引用溯源+规则词表+分类模型拦高风险'),
      BL('Q: 客户说"不如人工"？ → 分层归因+改进计划+先做高频高价值场景'),
      BL('Q: 数据安全/私有化/训练？ → SaaS/专属/私有化差异；不确定就说"确认后回复"'),
    ]
  }]
});

Packer.toBuffer(doc).then(buf => {
  fs.writeFileSync('/workspace/FDE面试速查卡.docx', buf);
  console.log('OK', buf.length);
});
