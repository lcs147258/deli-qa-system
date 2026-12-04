# scripts/xlsx_to_kb_md.py
# Excel 价目表 → 知识库 Markdown（行级转换 + 标题分块）。
#
# 核心思路（对价目表类文档的正确处理方式）：
#   1. **不转 PDF、不走 OCR** —— OCR 会丢行列对齐，价格数字错了在食安场景就是事故。
#      直接解析 xlsx，读**计算后的值**（data_only=True）而不是公式字符串。
#   2. **一个商品 = 一个 `###` 三级标题** —— 现成利用 loaders.py 的
#      MarkdownHeaderTextSplitter（按 #~#### 切章节），让每个商品**独立成一个 section**，
#      后面的 1200/300 窗口切分就不会把相邻商品混进同一个块。
#      这正是 RAGAS 实测里 context_precision 只有 0.68 的那个病根的解法。
#   3. **表头下沉到每一行** —— 每行写成自解释的自然语言句子，
#      否则"440"这个数字脱离表头，检索出来根本不知道是什么的价钱。
#   4. **缺值不编造** —— 价格缺失就省略该分句并标注"待补充"，绝不猜、绝不填 0。
#
# 用法：
#   python scripts/xlsx_to_kb_md.py --src "C:/Users/xxx/Desktop/菜单.xlsx" --course product
#   python scripts/xlsx_to_kb_md.py --src 菜单.xlsx --out data/product_data/菜单.md --dry-run

import argparse
import sys
from pathlib import Path

import openpyxl

sys.path.insert(0, str(Path(__file__).parent.parent))

# ── 列映射（0 起，按实际表头改）──────────────────────────────
COL_SEQ = 0      # 序号（不入库，仅用于排序/校验）
COL_NAME = 1     # 名称
COL_SPEC = 2     # 规格/包   如 "150g"
COL_PRICE = 3    # 单价      —— 单位需业务确认，默认 元/包
COL_PACKS = 4    # 包数      —— 每箱多少包
COL_BATCH = 5    # 批价      —— 单位需业务确认，默认 元/箱（整箱批发价）

HEADER_ROW = 0   # 表头所在行（0 起）；无表头则设 None

# ⚠️ 单位口径：从数据推断（单价×包数 ≈ 批价，如 12×40=480 ≈ 440 有批发折扣）。
#    上线前必须找业务方确认，写错了 RAG 会一本正经地报错价。
UNIT_PRICE = "元/包"
UNIT_BATCH = "元/箱"

DOC_TITLE = "产品批发价目表"
SECTION_TITLE = "商品明细"


def cell(v):
    """取单元格的干净文本；None/空串返回 ''。"""
    if v is None:
        return ""
    if isinstance(v, float) and v.is_integer():
        return str(int(v))
    return str(v).strip()


def row_to_sentence(r):
    """一行 → 一句自解释的自然语言。缺值就省略该分句。"""
    name = cell(r[COL_NAME] if COL_NAME < len(r) else "")
    if not name:
        return None

    parts = [f"{name}"]

    spec = cell(r[COL_SPEC] if COL_SPEC < len(r) else "")
    if spec:
        parts.append(f"规格 {spec}/包")

    price = cell(r[COL_PRICE] if COL_PRICE < len(r) else "")
    packs = cell(r[COL_PACKS] if COL_PACKS < len(r) else "")
    batch = cell(r[COL_BATCH] if COL_BATCH < len(r) else "")

    has_price = False
    if price:
        parts.append(f"单价 {price} {UNIT_PRICE}")
        has_price = True
    if packs:
        parts.append(f"每箱 {packs} 包")
    if batch:
        parts.append(f"整箱批发价 {batch} {UNIT_BATCH}")
        has_price = True

    if not has_price:
        parts.append("价格待业务补充")

    return "，".join(parts) + "。"


def convert(src: Path, out: Path, dry_run: bool = False):
    wb = openpyxl.load_workbook(src, data_only=True)   # ⚠️ 必须 data_only：读值不读公式
    ws = wb.worksheets[0]

    lines = [f"# {DOC_TITLE}", "", f"## {SECTION_TITLE}", ""]
    n_row = n_skip = n_miss_price = 0
    seen = {}  # 同名商品消歧：重复品在 ### 标题后追加序号，避免被合并成一块

    for i, r in enumerate(ws.iter_rows(values_only=True)):
        if HEADER_ROW is not None and i <= HEADER_ROW:
            continue
        if all(c is None or str(c).strip() == "" for c in r):
            n_skip += 1
            continue

        sent = row_to_sentence(r)
        if not sent:
            n_skip += 1
            continue
        if "价格待业务补充" in sent:
            n_miss_price += 1

        name = cell(r[COL_NAME])
        suffix = ""
        if name in seen:
            seen[name] += 1
            seq = cell(r[COL_SEQ]) if COL_SEQ < len(r) else ""
            suffix = f"（{seq}）" if seq.strip() else f"（{seen[name]}）"
        else:
            seen[name] = 1

        lines.append(f"### {name}{suffix}")
        lines.append("")
        lines.append(sent)
        lines.append("")
        n_row += 1

    text = "\n".join(lines).rstrip() + "\n"

    print(f"读表：{ws.title}  {ws.max_row} 行 × {ws.max_column} 列")
    print(f"转换：{n_row} 个商品 → 每个一个 ### 章节（独立成块）")
    print(f"跳过：{n_skip} 行（空行/无品名）")
    print(f"⚠️ 价格缺失：{n_miss_price} 行（已标注'价格待业务补充'，未编造）")

    if dry_run:
        print("\n--- 预览（前 12 行）---")
        print("\n".join(text.split("\n")[:14]))
        return

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(f"\n已写入：{out}  （{len(text)} 字符）")
    print("\n下一步入库：")
    print(f"  python scripts/build_knowledge_base.py --file {out.parent.name}/{out.name} --no-context")
    print("  （--no-context 跳过 Contextual RAG，省 132 次 LLM 调用；"
          "一个商品已经自解释，不需要再生成位置描述）")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="源 xlsx 路径")
    ap.add_argument("--out", default=None,
                    help="输出 md 路径，默认 data/{course}_data/<文件名>.md")
    ap.add_argument("--course", default="product",
                    help="业务分类 product/safety/ops/franchise/supply")
    ap.add_argument("--dry-run", action="store_true", help="只预览不写文件")
    args = ap.parse_args()

    src = Path(args.src)
    if not src.exists():
        raise SystemExit(f"文件不存在：{src}")

    out = Path(args.out) if args.out else Path(f"data/{args.course}_data/{src.stem}.md")
    convert(src, out, dry_run=args.dry_run)
