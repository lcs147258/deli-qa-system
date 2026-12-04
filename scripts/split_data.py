# scripts/split_data.py
# 把 bert_training/train.jsonl（已剔除 golden 泄漏）一次性分层切分为：
#   bert_training/train_split.jsonl  —— 训练集（约 80%）
#   bert_training/dev.jsonl          —— 固定开发集（约 20%，用于训练监控 + 调阈值）
#
# 关键约定：
#   1. 固定随机种子 42 —— 切分结果永久可复现，任何人重跑得到同样两个文件
#   2. 分层抽样 —— dev 中两类比例与全集一致，避免小类被切没
#   3. 只切一次 —— 以后新增样本追加进 train.jsonl 后默认进 train_split，
#      不要动不动重切；dev 一旦重切，历史训练曲线和阈值结论全部作废
#
# 用法：
#   python scripts/split_data.py                 # 默认 20% dev、种子 42
#   python scripts/split_data.py --dev-ratio 0.15 --seed 42

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).parent.parent
SRC = ROOT / "bert_training" / "train.jsonl"
TRAIN_OUT = ROOT / "bert_training" / "train_split.jsonl"
DEV_OUT = ROOT / "bert_training" / "dev.jsonl"


def load_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def dump_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main(dev_ratio: float, seed: int, force: bool):
    if not SRC.exists():
        sys.exit(f"找不到源文件：{SRC}")
    if not 0.05 <= dev_ratio <= 0.4:
        sys.exit("--dev-ratio 需在 0.05~0.4 之间")

    # 防误触：输出已存在时必须显式 --force 才覆盖，避免无意中重切污染 dev
    if (TRAIN_OUT.exists() or DEV_OUT.exists()) and not force:
        sys.exit(
            f"{TRAIN_OUT.name} / {DEV_OUT.name} 已存在。\n"
            "重切会让历史训练曲线和阈值结论失效；如确需重切请加 --force"
        )

    rows = load_jsonl(SRC)

    # 硬校验 1：字段完整、标签合法
    valid_labels = {"通用知识", "专业咨询"}
    for i, r in enumerate(rows):
        if "query" not in r or "label" not in r:
            sys.exit(f"第 {i + 1} 行缺 query/label 字段")
        if r["label"] not in valid_labels:
            sys.exit(f"第 {i + 1} 行标签非法：{r['label']}")

    # 硬校验 2：query 去重（重复句跨集会造成隐形泄漏）
    queries = [r["query"].strip() for r in rows]
    dup = len(queries) - len(set(queries))
    if dup:
        sys.exit(f"发现 {dup} 条重复 query，请先去重再切分")

    # 分层切分：每个标签内部独立洗牌取前 n_dev 条
    by_label = {}
    for r in rows:
        by_label.setdefault(r["label"], []).append(r)

    rng = random.Random(seed)
    dev, train_split = [], []
    plan = []
    for label in sorted(by_label):
        items = by_label[label][:]
        rng.shuffle(items)
        n_dev = round(len(items) * dev_ratio)
        dev.extend(items[:n_dev])
        train_split.extend(items[n_dev:])
        plan.append((label, len(items) - n_dev, n_dev))

    # 分别再洗一次，避免同标签样本在文件里扎堆
    rng.shuffle(dev)
    rng.shuffle(train_split)

    # 硬校验 3：总数守恒 + 两集零交集
    assert len(train_split) + len(dev) == len(rows), "切分后总数不一致"
    split_queries = {r["query"] for r in train_split}
    dev_queries = {r["query"] for r in dev}
    overlap = split_queries & dev_queries
    assert not overlap, f"train/dev 存在 {len(overlap)} 条交集"

    dump_jsonl(TRAIN_OUT, train_split)
    dump_jsonl(DEV_OUT, dev)

    # 打印切分报告：数量 + 各类占比，肉眼确认分层效果
    src_cnt = Counter(r["label"] for r in rows)
    tr_cnt = Counter(r["label"] for r in train_split)
    dv_cnt = Counter(r["label"] for r in dev)
    print(f"源文件 {SRC.name}：{len(rows)} 条（seed={seed}, dev_ratio={dev_ratio}）")
    print(f"{'标签':<6} {'全集':>5} {'train':>6} {'dev':>5}   dev中占比")
    for label, n_tr, n_dv in plan:
        print(f"{label:<6} {src_cnt[label]:>5} {n_tr:>6} {n_dv:>5}   "
              f"{n_dv / len(dev):.1%}")
    print(f"{'合计':<6} {len(rows):>5} {len(train_split):>6} {len(dev):>5}")
    print(f"\n已写出：\n  {TRAIN_OUT}\n  {DEV_OUT}")
    print("交集校验：0；总数守恒：通过")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dev-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force", action="store_true",
                        help="输出文件已存在时允许覆盖重切")
    args = parser.parse_args()
    main(args.dev_ratio, args.seed, args.force)
