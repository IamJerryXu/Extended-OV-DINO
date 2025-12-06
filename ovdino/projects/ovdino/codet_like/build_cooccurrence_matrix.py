import argparse
import json
from collections import defaultdict

import numpy as np


def build_matrix(input_json: str, output_path: str, num_classes: int = None):
    """读取 LVIS 标注，统计类别共现条件概率 P(j|i) 并保存为 .npy"""
    with open(input_json, "r") as f:
        data = json.load(f)
    anns = data.get("annotations", [])
    cats = data.get("categories", [])
    if num_classes is None:
        if cats:
            num_classes = max(c["id"] for c in cats) + 1
        else:
            num_classes = max(a["category_id"] for a in anns) + 1
    co_occ = np.zeros((num_classes, num_classes), dtype=np.float32)
    img_to_cats = defaultdict(set)
    for ann in anns:
        img_to_cats[ann["image_id"]].add(ann["category_id"])
    for cat_set in img_to_cats.values():
        cat_list = list(cat_set)
        for i in range(len(cat_list)):
            for j in range(len(cat_list)):
                if i == j:
                    continue
                co_occ[cat_list[i], cat_list[j]] += 1
    row_sum = co_occ.sum(axis=1, keepdims=True) + 1e-6
    co_matrix = co_occ / row_sum
    np.save(output_path, co_matrix)
    return co_matrix


def parse_args():
    ap = argparse.ArgumentParser(description="构建 LVIS 类别共现矩阵")
    ap.add_argument("--input-json", required=True, help="LVIS 标注路径 lvis_v1_train.json")
    ap.add_argument("--output", required=True, help="输出 .npy 路径")
    ap.add_argument("--num-classes", type=int, default=None, help="类别总数，可选")
    return ap.parse_args()


if __name__ == "__main__":
    args = parse_args()
    build_matrix(args.input_json, args.output, args.num_classes)
