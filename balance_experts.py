"""从校准集的逐层路由次数生成静态专家布局。"""
import argparse
import csv
import json
from pathlib import Path


def balanced_packing(hits, world_size=2):
    # 参考 DeepSeek EPLB 的等容量贪心装箱。每个专家只放一次。
    capacity = len(hits) // world_size
    ranks = [[] for _ in range(world_size)]
    loads = [0] * world_size
    for expert in sorted(range(len(hits)), key=hits.__getitem__, reverse=True):
        available = (r for r in range(world_size) if len(ranks[r]) < capacity)
        rank = min(available, key=loads.__getitem__)
        ranks[rank].append(expert)
        loads[rank] += hits[expert]
    return [expert for group in ranks for expert in group]


def build_map(path):
    # 长输入场景按 Prefill 统计。每行是一层在一个 step 上的逻辑专家命中次数。
    counts = {}
    with path.open() as f:
        reader = csv.DictReader(f)
        n = sum(key[1:].isdigit() and key.startswith("e") for key in reader.fieldnames)
        for row in reader:
            if row["stage"] == "prefill":
                hits = counts.setdefault(int(row["layer"]), [0] * n)
                for i in range(n):
                    hits[i] += int(row[f"e{i}"])
    return [balanced_packing(counts[i]) for i in range(len(counts))]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("counts", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.output.open("x") as f:
        json.dump(build_map(args.counts), f)
