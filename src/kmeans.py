"""K-means 聚类核心实现（仅使用 Python 标准库）。

提供两种初始化方式：
  - random: 从样本中无放回随机挑 k 个点
  - kmeans++: 按到已有中心的平方距离加权挑下一个中心，降低坏初始化概率

参考：MacQueen (1967), Arthur & Vassilvitskii (2007)。
"""

from __future__ import annotations

import math
import random
from typing import Iterable, Sequence


Point = Sequence[float]


def squared_distance(a: Point, b: Point) -> float:
    return sum((x - y) ** 2 for x, y in zip(a, b))


def _init_random(points: list[Point], k: int, rng: random.Random) -> list[Point]:
    return rng.sample(points, k)


def _init_plus_plus(points: list[Point], k: int, rng: random.Random) -> list[Point]:
    first = rng.choice(points)
    centers = [list(first)]
    for _ in range(1, k):
        dist2 = [min(squared_distance(p, c) for c in centers) for p in points]
        total = sum(dist2)
        if total <= 0:
            # 所有剩余点都已被选中（重复点情形），随机补一个。
            candidates = [p for p in points if p not in centers]
            centers.append(list(rng.choice(candidates or points)))
            continue
        threshold = rng.random() * total
        acc = 0.0
        for point, d2 in zip(points, dist2):
            acc += d2
            if acc >= threshold:
                centers.append(list(point))
                break
    return centers


def assign(points: list[Point], centers: list[Point]) -> list[int]:
    """把每个点分配给最近的中心，返回标签列表。"""
    labels = []
    for point in points:
        best = min(range(len(centers)), key=lambda i: squared_distance(point, centers[i]))
        labels.append(best)
    return labels


def _update_centers(points: list[Point], labels: list[int], k: int, rng: random.Random) -> list[Point]:
    sums = [[0.0] * len(points[0]) for _ in range(k)]
    counts = [0] * k
    for point, label in zip(points, labels):
        for j, value in enumerate(point):
            sums[label][j] += value
        counts[label] += 1

    centers = []
    for i in range(k):
        if counts[i] == 0:
            # 空簇：用离当前中心最远的点重新激活，避免中心消失。
            farthest = max(points, key=lambda p: min(squared_distance(p, c) for c in centers) if centers else 0.0)
            centers.append(list(farthest))
        else:
            centers.append([value / counts[i] for value in sums[i]])
    return centers


def fit(
    points: Iterable[Point],
    k: int,
    *,
    max_iter: int = 100,
    tol: float = 1e-6,
    seed: int = 0,
    init: str = "kmeans++",
) -> dict:
    """训练 K-means 模型。

    返回 dict: centers, labels, inertia, n_iter, history(每轮 inertia), init。
    """
    points = [list(p) for p in points]
    if not points:
        raise ValueError("样本集不能为空")
    if not 1 <= k <= len(points):
        raise ValueError("k 必须介于 1 和样本数之间")
    if init not in ("random", "kmeans++"):
        raise ValueError("init 只能是 random 或 kmeans++")

    rng = random.Random(seed)
    centers = _init_plus_plus(points, k, rng) if init == "kmeans++" else _init_random(points, k, rng)

    history: list[float] = []
    for iteration in range(1, max_iter + 1):
        labels = assign(points, centers)
        inertia = sum(squared_distance(p, centers[label]) for p, label in zip(points, labels))
        history.append(inertia)
        new_centers = _update_centers(points, labels, k, rng)
        shift = max(squared_distance(a, b) for a, b in zip(centers, new_centers))
        centers = new_centers
        if shift <= tol:
            break

    labels = assign(points, centers)
    inertia = sum(squared_distance(p, centers[label]) for p, label in zip(points, labels))
    return {
        "centers": centers,
        "labels": labels,
        "inertia": inertia,
        "n_iter": len(history),
        "history": history,
        "init": init,
        "seed": seed,
        "k": k,
    }


def predict(point: Point, centers: list[Point]) -> int:
    return min(range(len(centers)), key=lambda i: squared_distance(point, centers[i]))


def silhouette_score(points: list[Point], labels: list[int]) -> float | None:
    """平均轮廓系数，取值 [-1, 1]，越大表示簇内紧、簇间远。k=1 时无定义。"""
    clusters = sorted(set(labels))
    if len(clusters) < 2:
        return None
    points = [list(p) for p in points]
    scores = []
    for i, point in enumerate(points):
        same = [j for j, lab in enumerate(labels) if lab == labels[i] and j != i]
        if not same:
            continue
        a = sum(squared_distance(point, points[j]) for j in same) / len(same)
        b = float("inf")
        for other in clusters:
            if other == labels[i]:
                continue
            members = [j for j, lab in enumerate(labels) if lab == other]
            if members:
                b = min(b, sum(squared_distance(point, points[j]) for j in members) / len(members))
        if math.isinf(b):
            continue
        scores.append(0.0 if a == b == 0 else (b - a) / max(a, b))
    return sum(scores) / len(scores) if scores else None
