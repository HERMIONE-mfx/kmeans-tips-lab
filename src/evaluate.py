"""评估工具：肘部法、轮廓系数、簇画像与初始化稳定性。"""

from __future__ import annotations

from statistics import mean, pstdev

from data_utils import FEATURES, tip_rate
from kmeans import fit, silhouette_score


def sweep(points, k_values=range(1, 7), *, seed=0, init="kmeans++", max_iter=100):
    """对一组 k 分别训练，返回指标列表。"""
    results = []
    for k in k_values:
        model = fit(points, k, seed=seed, init=init, max_iter=max_iter)
        results.append({
            "k": k,
            "inertia": round(model["inertia"], 4),
            "silhouette": None if k == 1 else round(silhouette_score(points, model["labels"]) or 0, 4),
            "iterations": model["n_iter"],
        })
    return results


def cluster_profiles(rows, points, labels, k):
    """按簇汇总均值、标准差与小费比例，便于给簇命名。"""
    profiles = []
    for cluster in range(k):
        idx = [i for i, lab in enumerate(labels) if lab == cluster]
        profile = {
            "cluster": cluster,
            "count": len(idx),
            "share": round(len(idx) / len(rows), 3),
        }
        for j, name in enumerate(FEATURES):
            values = [points[i][j] for i in idx]
            profile[name] = round(mean(values), 2)
            profile[name + "_std"] = round(pstdev(values), 2)
        profile["tip_rate_pct"] = round(mean(tip_rate(rows[i]) for i in idx), 2)
        profiles.append(profile)
    return profiles


def stability(points, k, seeds=range(10), init="random", max_iter=100):
    """不同随机种子的 inertia 分布，用来观察初始化敏感性。"""
    inertias = []
    for seed in seeds:
        model = fit(points, k, seed=seed, init=init, max_iter=max_iter)
        inertias.append(model["inertia"])
    return {
        "init": init,
        "k": k,
        "min": round(min(inertias), 4),
        "max": round(max(inertias), 4),
        "mean": round(mean(inertias), 4),
        "spread": round(max(inertias) - min(inertias), 4),
        "runs": len(inertias),
    }
