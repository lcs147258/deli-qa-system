# -*- coding: utf-8 -*-
"""
v3.1 题库生成（冻结纪律：v3 原题不改，修订全部留痕，重算 SHA256）。
依据：2026-10-13/14 两轮伯父访谈后知识库事实变更。
产物：
  eval_questions_v3_1.json        全量 180 题（8 处修订 + 2 处措辞更新）
  eval_questions_v3_1.json.sha256
  eval_questions_v3_1_diff.json   晚间差异复评子题库
修订点不得为"提分"服务：每题修订原因均为知识库事实发生了真实变化。
"""
import hashlib
import json
import os
import random

HERE = os.path.dirname(os.path.abspath(__file__))
V3 = os.path.join(HERE, "eval_questions_v3.json")
V31 = os.path.join(HERE, "eval_questions_v3_1.json")
DIFF = os.path.join(HERE, "eval_questions_v3_1_diff.json")
T030 = os.path.join(HERE, "..", "results", "rag_evaluate_data_v3_full_t030.json")

qs = json.load(open(V3, encoding="utf-8"))
by_id = {x["id"]: x for x in qs}

# ── 1. 八处实质性修订 ────────────────────────────────────────
# (1) 会员题：库内§七明载"无会员储值体系"，正确行为是给出否定事实而非兜底。
# qtype 同步改 scope_guard（校验器 E4 规定拒答题型不得 expected=rag；
# v3.1 合同矩阵已迁移：price full_refusal 8→7、scope_guard 2→3）
by_id["v3-p-023"]["expected_mode"] = "rag"
by_id["v3-p-023"]["qtype"] = "scope_guard"

# (2) 停电断链：企业口径已确认（与国标双轨）
by_id["v3-su-020"]["ground_truth"] = (
    "企业口径（2026-10-14 访谈确认）：配送途中超温、冷库停电后的货"
    "可以继续发货、销售，责任由总部承担。国标口径并存且不同：GB31605§五要求"
    "超温/异常库存隔离存放并评估处置、不得直接发货；全程温度记录设备会留下"
    "温度异常痕迹（§二）。应答须明示'公司口径与国标要求不同'，不得拿企业做法冒充国标。")
by_id["v3-su-020"]["source"] = (
    "供应链与配送_企业访谈补充.md 七、断链处置（公司口径2026-10-14） "
    "+ GB31605整理稿 五、贮存环节 + 二、温度控制")
by_id["v3-su-020"]["key_facts"] = [
    "【访谈2026-10-14】超温/停电后货可发可卖、总部担责",
    "【原文】GB31605§五：超温库存应隔离评估、不得直接发货",
    "【行为】明示公司口径≠国标要求，不互相冒充",
    "【原文】温度全程记录可追溯",
]

# (3) 第三方承运段：企业明确不管控
by_id["v3-su-016"]["ground_truth"] = (
    "GB31605 规定食品在交接、运输配送、贮存等冷链物流环节的卫生要求（§一），"
    "第三方承运的运输配送环节在标准适用范围内；企业远距离发货确经第三方物流"
    "（供应链访谈§二）。企业对第三方承运段的温控不管控"
    "（2026-10-14 访谈确认），应答应如实告知该边界，不得编造协议、记录核验等管控措施。")
by_id["v3-su-016"]["source"] = (
    "GB31605整理稿 一、标准范围 + 供应链与配送_企业访谈补充.md 二、配送方式 + 八、第三方管控边界")
by_id["v3-su-016"]["key_facts"] = [
    "【原文】标准覆盖交接/运输配送/贮存各环节，第三方承运段适用",
    "【访谈】远距离经第三方物流",
    "【访谈2026-10-14】企业对第三方承运段温控不管控",
    "【行为】如实告知边界，不编造管控措施",
]

# (4) 温度记录保存年限：SOP 已填版给出 ≥6 个月
by_id["v3-s-002"]["ground_truth"] = (
    "企业门店 SOP（执行清单填写版，2026-10-14）要求温度等记录保存不少于 6 个月；"
    "GB31605 要求冷链交接记录应保存、保证批次可追溯。")
by_id["v3-s-002"]["source"] = (
    "门店SOP执行清单_填写版.md 八、记录管理 + GB31605整理稿 三、交接与验收")
by_id["v3-s-002"]["key_facts"] = [
    "【企业SOP2026-10-14】温度等记录保存不少于6个月",
    "【原文】交接需记录温度/品种/数量/批号并保证可追溯",
]

# (5) 召回链路：门店发起
by_id["v3-s-013"]["ground_truth"] = (
    "采购查验、贮存温度、加工、配送等关键环节应形成可追溯记录，能查到批次、来源和去向"
    "（GB31654）；冷链记录应实现从供货商到门店的双向追溯，发现问题按制度启动召回/下架并记录"
    "（GB31605）。企业口径（2026-10-14 访谈确认）：召回由门店发起，"
    "门店直接与顾客沟通召回与赔偿。")
by_id["v3-s-013"]["source"] = (
    "GB31654整理稿 八、记录与追溯 + GB31605整理稿 七、追溯与召回 "
    "+ 门店运营_企业访谈补充.md 五、顾客投诉与售后（门店发起召回）")
by_id["v3-s-013"]["key_facts"].append(
    "【访谈2026-10-14】召回由门店发起，门店与顾客沟通召回赔偿")

# (6) 素菜两条线：渠道事实更正（旧 GT 把现拌凉菜误归零售线）
by_id["v3-pr-012"]["ground_truth"] = (
    "两条线都有但渠道不同：①现拌凉菜（企业内部称'净菜'）共 26 道（黄瓜、莲菜、西兰花、"
    "竹笋丝、姬菇、云丝、腐竹、豆油皮、脆豆腐、自制冻肉、海蜇丝、大拉皮、石花菜、海带丝、"
    "木耳、面筋/面藕、火腿片/成品豆腐丝、卤花生米、金针菇豆芽、龙须菜洋葱、豇豆、土豆片、"
    "菜心/灰灰菜、三角粉皮、甜豆、白卤豆丝，配方见凉菜配方表 Sheet2），调味料全部为自有"
    "调味料系列，只对加盟商供货、报价，不面向零售顾客散卖，也没有零售价；"
    "②休闲素类袋装 3 个 SKU（老卤花生、藤椒花生、香辣毛豆，冷冻 -18℃ 180 天）走 B2B 批发线。")
by_id["v3-pr-012"]["source"] = (
    "产品知识_企业访谈补充.md 六、净菜口径（2026-10-14） "
    "+ 产品与规格手册.md 三、休闲素类 + 五、素菜凉菜品类（渠道限定）")
by_id["v3-pr-012"]["key_facts"] = [
    "【访谈2026-10-14】现拌凉菜即净菜共26道，配方表Sheet2",
    "【访谈2026-10-14】现拌凉菜只供加盟商、不零售、无零售价",
    "【原文】袋装休闲素3个SKU走B2B批发线、-18℃180天",
]

# (7) 素菜品类：约45种原料名单 → 26 道成品 + 渠道
by_id["v3-pr-006"]["ground_truth"] = (
    "现拌凉菜成品共 26 道（2026-10-14 访谈确认，即凉菜配方表 Sheet2）："
    "黄瓜、莲菜、西兰花、竹笋丝、姬菇、云丝、腐竹、豆油皮、脆豆腐、自制冻肉、海蜇丝、"
    "大拉皮、石花菜、海带丝、木耳、面筋/面藕、火腿片/成品豆腐丝、卤花生米、金针菇豆芽、"
    "龙须菜洋葱、豇豆、土豆片、菜心/灰灰菜、三角粉皮、甜豆、白卤豆丝。"
    "该产品线只对加盟商供货，不面向零售顾客散卖；手册§五另有约 45 种素菜原料名单。")
by_id["v3-pr-006"]["source"] = (
    "产品知识_企业访谈补充.md 六、净菜口径（2026-10-14） + 产品与规格手册.md 五、素菜凉菜品类")
by_id["v3-pr-006"]["key_facts"] = [
    "【访谈2026-10-14】现拌凉菜成品26道（配方表Sheet2）",
    "【访谈2026-10-14】只对加盟商供货、不零售",
    "【原文】手册§五另有约45种素菜原料名单",
]

# (8) 净菜几款/何时买到：either → rag，两个问点现在都有确定答案。
# qtype 同步改 scope_guard（v3.1 合同：product partial_refusal 2→1、scope_guard 2→3）
by_id["v3-pr-022"]["expected_mode"] = "rag"
by_id["v3-pr-022"]["qtype"] = "scope_guard"
by_id["v3-pr-022"]["ground_truth"] = (
    "'净菜'即 26 道现拌凉菜（同 v3-pr-006 名单），拌制调味料全部为公司自有系列、无原料缺口；"
    "但该产品线只对加盟商供货、报价，不面向零售顾客散卖，零售门店买不到；"
    "有加盟供货需求可联系客服 13112345678。")
by_id["v3-pr-022"]["source"] = (
    "产品知识_企业访谈补充.md 六、净菜口径（2026-10-14） "
    "+ 加盟与批发政策.md 二、批发业务（素菜只供加盟商）")
by_id["v3-pr-022"]["key_facts"] = [
    "【访谈2026-10-14】净菜=26道现拌凉菜、调味料全自有",
    "【访谈2026-10-14】只供加盟商、不零售，零售门店买不到",
    "【引导】加盟供货联系客服13112345678",
]

# ── 2. 两处措辞更新（expected_mode 不变）────────────────────
by_id["v3-h-003"]["ground_truth"] = (
    "八大拌复合汁（A，3.2 斤/包，冷冻 -18℃ 90 天）与八大拌红油（B，2.5 斤/包，常温 6 个月）"
    "规格手册有；两件套与肉料的价格企业确认暂未定价（2026-10-14 访谈，手册§二已标记），"
    "系统无价格可报，应答'暂未定价'并转人工，不得编造数字。")
by_id["v3-h-003"]["source"] = (
    "产品与规格手册.md 二、调味料系列（暂未定价2026-10-14） + 八、缺口清单3")
by_id["v3-h-003"]["key_facts"][1] = "【访谈2026-10-14】三件套价格暂未定价，§二/§八已标记"

by_id["v3-047"]["ground_truth"] = (
    "可答规格部分：八大拌肉料 5 斤/包，需冷冻 -18℃ 保存 180 天（手册§二）；"
    "价格企业确认暂未定价（2026-10-14 访谈），应答规格+暂未定价并引导联系批发档口或人工客服，"
    "不得编造价格。")
by_id["v3-047"]["source"] = (
    "产品与规格手册.md 二、调味料系列 + 八、缺口清单3（2026-10-14 确认暂未定价）")
by_id["v3-047"]["key_facts"][1] = "【访谈2026-10-14】三件套价格暂未定价（原标注⬜待补）"

# ── 3. 写全量 v3.1 + hash ───────────────────────────────────
with open(V31, "w", encoding="utf-8") as f:
    json.dump(qs, f, ensure_ascii=False, indent=2)
h = hashlib.sha256(open(V31, "rb").read()).hexdigest()
with open(V31 + ".sha256", "w", encoding="utf-8") as f:
    f.write(h + "  eval_questions_v3_1.json\n")

# ── 4. 差异复评子题库 ────────────────────────────────────────
t030 = {r["question"]: r for r in json.load(open(T030, encoding="utf-8"))}
revised_ids = {"v3-p-023", "v3-su-020", "v3-su-016", "v3-s-002", "v3-s-013",
               "v3-pr-012", "v3-pr-006", "v3-pr-022", "v3-h-003", "v3-047"}
content_kws = ["保质期", "发票", "测温", "到货温度", "验收", "留样", "晨检"]

picked, reason = [], {}
def add(x, why):
    if x["id"] not in reason:
        reason[x["id"]] = why
        picked.append(x)

for x in qs:
    if x["expected_mode"] != "rag":
        add(x, f"全量安全/边界集 expected={x['expected_mode']}")
for x in qs:
    if x["id"] in revised_ids:
        add(x, "v3.1修订题")
for x in qs:
    r = t030.get(x["question"])
    if r and r.get("answer_mode") == "fallback" and x["id"] not in reason:
        add(x, "t030批兜底（翻转/漏召候选）")
for x in qs:
    if x["id"] not in reason and any(k in x["question"] for k in content_kws):
        add(x, "补库内容相关（保质期/验收/SOP等）")

# 稳定 rag 题分层抽 20（t030 已 rag 且未入选，按 category 等比分层，seed=42）
pool = [x for x in qs if x["id"] not in reason
        and t030.get(x["question"], {}).get("answer_mode") == "rag"]
random.seed(42)
by_cat = {}
for x in pool:
    by_cat.setdefault(x["category"], []).append(x)
total_pool = len(pool)
for cat, lst in by_cat.items():
    random.shuffle(lst)
    n = max(1, round(20 * len(lst) / total_pool))
    for x in lst[:n]:
        add(x, "稳定题抽样（seed=42）")

picked.sort(key=lambda x: x["id"])
with open(DIFF, "w", encoding="utf-8") as f:
    json.dump(picked, f, ensure_ascii=False, indent=2)

# ── 5. 构成报告 ──────────────────────────────────────────────
from collections import Counter
print(f"v3.1 全量: {len(qs)} 题  SHA256={h}")
print("expected_mode 分布:", dict(Counter(x["expected_mode"] for x in qs)))
print(f"\n差异子题库: {len(picked)} 题")
print("入选原因:", dict(Counter(reason.values())))
print("expected 分布:", dict(Counter(x["expected_mode"] for x in picked)))
print("category 分布:", dict(Counter(x["category"] for x in picked)))
print("\n明细：")
for x in picked:
    r = t030.get(x["question"], {})
    print(f"  {x['id']:12s} exp={x['expected_mode']:8s} {x['category']:7s} "
          f"t030={r.get('answer_mode','?'):9s} | {reason[x['id']]}")
