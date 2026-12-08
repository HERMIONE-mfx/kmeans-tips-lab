"""读取 tips.csv，构造用于聚类的数值特征。"""

from __future__ import annotations

import csv
import math
from pathlib import Path

FEATURES = ("total_bill", "tip", "size")


def load_tips(path: str | Path):
    """返回 (rows, points)。rows 保留原始字段，points 为 FEATURES 对应的向量。"""
    path = Path(path)
    with path.open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    points = []
    for row in rows:
        point = [float(row[name]) for name in FEATURES]
        points.append(point)
    return rows, points


def standardize(points):
    """按每个维度的均值与总体标准差做 z-score 标准化。"""
    n = len(points)
    dims = len(points[0])
    means = [sum(p[j] for p in points) / n for j in range(dims)]
    stds = [
        math.sqrt(sum((p[j] - means[j]) ** 2 for p in points) / n) or 1.0
        for j in range(dims)
    ]
    scaled = [[(p[j] - means[j]) / stds[j] for j in range(dims)] for p in points]
    return scaled, means, stds


def tip_rate(row) -> float:
    bill = float(row["total_bill"])
    return float(row["tip"]) / bill * 100 if bill else 0.0
