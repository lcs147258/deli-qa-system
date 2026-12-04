# backend/faq/slot_guard.py
# FAQ 命中后的「属性槽位一致性校验」——纯规则、零 LLM 开销。

# 为什么需要它
# ------------
# FAQ 通道的分数是「全语料 softmax 后的概率质量占比」，它衡量的是**竞争格局**，
# 不是「答得对不对」。当一个主体（比如「去骨猪蹄」）在库里只对应一条问答时，
# 任何带这个词的 query 都能独占 softmax 拿到 ~1.000 分：
#
#     客人问「去骨猪蹄什么时候过期？」  -> 命中「去骨猪蹄多少钱？」 -> 返回价格
#
# 这类误判靠调阈值挡不住（它们本身就是满分），必须在命中之后再加一道校验：
# 客人问的属性，和命中的那条诗词是不是同一件事。
#
# 语义（保守）
# ------------
#   双方槽位都能认出 且 无交集  -> 拦下，转 RAG
#   任一方认不出                -> 放行（宁可放过，也不因识别失败误伤正常命中）
#
# 词典维护
# --------
# 关键词表依赖人工穷举，必然有覆盖不到的口语/方言。上线后应对 `faq.slot_mismatch`
# 与命中日志做持续 mining 补齐。详见 docs/FAQ阈值标定记录.md。

from backend.core.logger import get_logger

logger = get_logger(__name__)

# 属性槽位 -> 触发词（越全越好；方言口语同样要收）
SLOT_KEYWORDS = {
    "价格": [
        "多少钱", "多少一斤", "多少钱一斤", "多少钱一包", "多少钱一份", "多少钱一盒",
        "价格", "价位", "贵不贵", "贵吗", "几块钱", "什么价", "啥价", "好多钱",
        "售价", "定价", "报价", "收费", "批发价", "零售价", "怎么卖", "咋卖",
    ],
    "保质期": [
        "保质期", "保质", "过期", "过期没", "能放多久", "可以放多久", "放多久",
        "多久过期", "有效期", "什么时候过期", "到期", "生产日期", "能保存多久",
        "能放几天", "能搁多久", "放多久不会坏",
    ],
    "储存": [
        "保存", "储存", "存放", "咋存放", "常温", "冷藏", "冷冻", "放冰箱",
        "怎么放", "要不要冷冻", "需要冷藏", "常温还是冷藏", "放常温下行吗",
    ],
    "新鲜度": [
        "新鲜", "变质", "坏了", "坏了吗", "馊", "酸了", "放坏了", "坏没坏",
        "酸了怎么办", "咋看坏没坏",
    ],
    "食用方法": [
        "怎么吃", "咋吃", "加热", "用不用热", "要不要热", "需要加热", "即食",
        "食用方法", "吃法", "可以吃吗", "可以直接吃", "微波炉",
    ],
}


# ── 主体（品类）锚点：属性槽位回答不了"是不是同一个产品" ──────────────
# 实测反例（2026-10-16）：
#     query「压耳朵多少钱一斤」 -> FAQ 命中「猪耳朵多少钱一斤？」
#     -> 返回"精品五香猪耳朵30/32元、猪耳层层脆35元"
#     但压耳朵是另一个 SKU，产品与规格手册 4.2 明确 39 元/斤。
#   两侧属性槽位都是「价格」，属性校验放行 → 报出差 4~9 元/斤的错价。
#
# 判定规则（保守）：
#   ① 只有两侧都在**同一品类组**里认出锚点时才比较（跨组无从判断，直接放行）
#   ② 组内只要存在一对锚点有子串包容关系（如「猪耳」⊂「猪耳朵」）就算同一主体，放行
#   ③ 互不包含（「压耳朵」vs「猪耳朵」）才判不同产品 → 拦下转 RAG
# 包容匹配是关键：它让「精品五香猪耳(散)」「五香猪耳丝」这类下位词仍能命中
# 「猪耳朵多少钱一斤」这条总括问答，不会被误拦。
PRODUCT_GROUPS = {
    "猪耳": ["猪耳", "猪耳朵", "五香猪耳朵", "精品五香猪耳", "五香猪耳丝",
             "压耳朵", "猪耳层层脆"],
    "鸡爪": ["鸡爪", "虎皮鸡爪", "麻辣虎皮鸡爪", "五香虎皮鸡爪", "招牌酱鸡爪"],
    "猪蹄": ["猪蹄", "猪手", "五香猪蹄", "去骨猪蹄", "两开麻辣去骨猪蹄",
             "五香去骨猪蹄", "麻辣猪蹄块", "五香猪蹄块"],
    "肥肠": ["肥肠", "卤香肥肠", "四喜肥肠", "原例肠", "陈捌肠", "陈刚肠",
             "清卤肥肠", "亚明肥肠"],
    "猪头肉": ["猪头肉", "精品猪头肉", "鲜卤猪头肉", "老卤猪头肉",
               "冻品五香猪头肉", "精品白皮猪头肉", "猪头垛子肉"],
    "牛腱牛肉": ["牛腱", "牛腱子", "腱芯", "板腱", "花腱", "酱牛肉",
                 "腊牛腱", "酱牛腱"],
    "整鸡": ["烧鸡", "三黄鸡", "椒麻鸡", "荷叶鸡", "手撕鸡", "麻椒鸡"],
    "烤鸭": ["烤鸭", "啤酒烤鸭"],
    "香肠": ["香肠", "拇指肠"],
    "猪肝": ["猪肝"],
    "皮冻": ["皮冻"],
    "肘子": ["肘子"],
    "水产": ["小墨鱼", "八爪鱼", "花螺王", "花鲤王", "小龙虾"],
    "调味料": ["料汁", "五香料汁", "鲜香汁", "鲜辣汁", "葱油", "红油",
               "辣椒酱", "味粉"],
}


def slots_of(text: str) -> set:
    """识别一段文本属于哪些属性槽位；认不出时返回空集。"""
    if not text:
        return set()
    return {name for name, kws in SLOT_KEYWORDS.items() if any(k in text for k in kws)}


def anchors_of(text: str) -> dict:
    """识别一段文本在各品类组里命中了哪些产品锚点。返回 {组名: [锚点]}。"""
    if not text:
        return {}
    out = {}
    for group, names in PRODUCT_GROUPS.items():
        hit = [n for n in names if n in text]
        if hit:
            out[group] = hit
    return out


def subject_ok(query: str, hit_question: str) -> bool:
    """
    query 与命中问句的主体（产品品类）是否相容。

    :return: True = 放行；False = 拦下（调用方应转 RAG）
    """
    qa, ha = anchors_of(query), anchors_of(hit_question)
    for group, q_names in qa.items():
        h_names = ha.get(group)
        if not h_names:
            continue  # 命中侧该组认不出产品，无从比较 -> 放行
        # 存在任意一对有子串包容关系即视为同一主体
        if any(a in b or b in a for a in q_names for b in h_names):
            continue
        logger.info("faq.subject_mismatch", query=query, hit=hit_question,
                    group=group, query_anchors=q_names, hit_anchors=h_names)
        return False
    return True


def consistent(query: str, hit_question: str) -> bool:
    """
    query 与命中问句是否答得对：先校验属性槽位，再校验主体（产品品类）。

    :return: True = 放行；False = 拦下（调用方应转 RAG）
    """
    q_slots, h_slots = slots_of(query), slots_of(hit_question)
    if not q_slots or not h_slots:
        return True  # 认不出就放行，避免误伤
    if not (q_slots & h_slots):
        logger.info("faq.slot_mismatch", query=query, hit=hit_question,
                    query_slots=sorted(q_slots), hit_slots=sorted(h_slots))
        return False
    # 属性槽位一致还不够：还得确认问的是同一个产品（见 PRODUCT_GROUPS 注释里的压耳朵反例）
    return subject_ok(query, hit_question)
