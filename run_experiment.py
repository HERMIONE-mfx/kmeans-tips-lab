"""餐厅消费分群实验：K-means 训练、评估与可视化。

运行：python3 run_experiment.py
核心算法只依赖标准库；绘图部分可选依赖 matplotlib。
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from data_utils import load_tips, standardize  # noqa: E402
from evaluate import cluster_profiles, stability, sweep  # noqa: E402
from kmeans import fit, silhouette_score  # noqa: E402


def ensure_dirs():
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "screenshots").mkdir(exist_ok=True)


def write_tables(summary):
    results = ROOT / "results"
    (results / "metrics.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    with (results / "metrics.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["k", "inertia", "silhouette", "iterations"])
        writer.writeheader()
        for row in summary["sweep"]:
            writer.writerow({key: row.get(key, "") for key in writer.fieldnames})

    lines = [
        "# 簇画像（K-means++，k=3）",
        "",
        f"数据：{summary['n_samples']} 条餐厅账单；特征：账单金额、小费、用餐人数（z-score 标准化）。",
        "",
        "| 簇 | 样本数 | 占比 | 平均账单($) | 平均小费($) | 平均人数 | 平均小费比例 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for p in summary["profiles"]:
        lines.append(
            f"| {p['cluster']} | {p['count']} | {p['share']:.1%} | {p['total_bill']} | "
            f"{p['tip']} | {p['size']} | {p['tip_rate_pct']}% |"
        )
    lines += [
        "",
        "说明：簇编号由算法内部索引给出，仅用于区分，本身没有大小含义。",
        "",
    ]
    (results / "cluster_profiles.md").write_text("\n".join(lines), encoding="utf-8")


def make_plots(summary, rows, points, scaled):
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
        plt.rcParams["axes.unicode_minus"] = False
    except ImportError:
        print("未安装 matplotlib，跳过绘图（算法与指标不受影响）。")
        return

    labels = summary["final_labels"]
    centers = summary["final_centers_scaled"]
    colors = ["#3B82F6", "#F97316", "#10B981", "#8B5CF6", "#EF4444", "#EAB308"]

    # 1) 聚类散点图（原始账单/小费坐标，点大小表示用餐人数）
    fig, ax = plt.subplots(figsize=(8, 5.6), dpi=150)
    for cluster in range(summary["final_k"]):
        idx = [i for i, lab in enumerate(labels) if lab == cluster]
        x = [float(rows[i]["total_bill"]) for i in idx]
        y = [float(rows[i]["tip"]) for i in idx]
        s = [float(rows[i]["size"]) * 18 for i in idx]
        ax.scatter(x, y, s=s, alpha=0.65, color=colors[cluster % len(colors)],
                   edgecolor="white", linewidth=0.6, label=f"簇 {cluster} (n={len(idx)})")
    cx = [c[0] * summary["stds"][0] + summary["means"][0] for c in centers]
    cy = [c[1] * summary["stds"][1] + summary["means"][1] for c in centers]
    ax.scatter(cx, cy, marker="X", s=230, color="#111827", edgecolor="white", linewidth=1.2,
               zorder=5, label="聚类中心")
    for i, (x, y) in enumerate(zip(cx, cy)):
        ax.annotate(f"C{i}", (x, y), xytext=(8, 6), textcoords="offset points",
                    fontsize=10, fontweight="bold", color="#111827")
    ax.set(xlabel="账单金额 total_bill ($)", ylabel="小费 tip ($)",
           title="K-means 聚类结果：餐厅消费分群 (k=3)")
    ax.grid(alpha=0.2)
    ax.legend(loc="upper left", frameon=True)
    fig.tight_layout()
    fig.savefig(ROOT / "results" / "clusters.png")
    plt.close(fig)

    # 2) 肘部法 + 轮廓系数
    ks = [r["k"] for r in summary["sweep"]]
    inertia = [r["inertia"] for r in summary["sweep"]]
    sil = [r["silhouette"] if r["silhouette"] is not None else float("nan") for r in summary["sweep"]]
    fig, ax1 = plt.subplots(figsize=(8, 5), dpi=150)
    ax1.plot(ks, inertia, "o-", color="#2563EB", linewidth=2, label="簇内平方和 inertia")
    ax1.set(xlabel="簇数 k", ylabel="inertia (标准化空间)", title="肘部法与轮廓系数")
    ax1.grid(alpha=0.2)
    ax2 = ax1.twinx()
    ax2.plot(ks, sil, "s--", color="#DC2626", linewidth=2, label="平均轮廓系数")
    ax2.set(ylabel="平均轮廓系数", ylim=(-0.1, 0.8))
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right")
    fig.tight_layout()
    fig.savefig(ROOT / "results" / "elbow_silhouette.png")
    plt.close(fig)

    # 3) 初始化稳定性对比
    fig, ax = plt.subplots(figsize=(7.4, 4.6), dpi=150)
    for name, color in (("random", "#F97316"), ("kmeans++", "#059669")):
        key = "stability_" + name
        if key in summary:
            info = summary[key]
            ax.bar(name, info["spread"], color=color, alpha=0.85)
            ax.text(name, info["spread"], f"  spread={info['spread']:.3f}\n  min={info['min']:.3f}",
                    ha="center", va="bottom", fontsize=9)
    ax.set(ylabel="10 次运行中 inertia 的极差", title="初始化方式对结果稳定性的影响 (k=3)")
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(ROOT / "results" / "initialization.png")
    plt.close(fig)

    # 4) 最终模型的 inertia 收敛曲线
    fig, ax = plt.subplots(figsize=(7.4, 4.2), dpi=150)
    ax.plot(range(1, len(summary["final_history"]) + 1), summary["final_history"],
            "o-", color="#2563EB", linewidth=2, markersize=5)
    ax.set(xlabel="迭代次数", ylabel="inertia", title="K-means 收敛过程（K-means++，10 次重启最优）")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(ROOT / "results" / "convergence.png")
    plt.close(fig)


def main():
    ensure_dirs()
    rows, points = load_tips(ROOT / "data" / "tips.csv")
    scaled, means, stds = standardize(points)

    sweep_pp = sweep(scaled, range(1, 7), init="kmeans++", seed=0)
    sweep_rand = sweep(scaled, range(1, 7), init="random", seed=0)
    valid = [r for r in sweep_pp if r["silhouette"] is not None]
    best = max(valid, key=lambda r: r["silhouette"])

    final_k = 3  # 结合肘部法与可解释性选定；轮廓系数最优的 k=2 作为对照写入报告。
    # 多次重启取 inertia 最小的模型，缓解局部最优。
    candidates = [fit(scaled, final_k, seed=seed, init="kmeans++", max_iter=100)
                  for seed in range(10)]
    final = min(candidates, key=lambda model: model["inertia"])
    profiles = cluster_profiles(rows, points, final["labels"], final_k)

    summary = {
        "dataset": "seaborn tips.csv (真实餐厅账单记录)",
        "n_samples": len(rows),
        "features": list(points[0].keys()) if hasattr(points[0], "keys") else ["total_bill", "tip", "size"],
        "means": [round(v, 4) for v in means],
        "stds": [round(v, 4) for v in stds],
        "sweep": sweep_pp,
        "sweep_random": sweep_rand,
        "best_by_silhouette": best,
        "final_k": final_k,
        "final_seed": final["seed"],
        "final_inertia": round(final["inertia"], 4),
        "restart_inertias": [round(m["inertia"], 4) for m in candidates],
        "final_iterations": final["n_iter"],
        "final_silhouette": round(silhouette_score(scaled, final["labels"]) or 0, 4),
        "final_centers_scaled": final["centers"],
        "final_labels": final["labels"],
        "final_history": [round(v, 4) for v in final["history"]],
        "profiles": profiles,
        "stability_random": stability(scaled, final_k, init="random"),
        "stability_kmeans++": stability(scaled, final_k, init="kmeans++"),
    }
    write_tables(summary)
    make_plots(summary, rows, points, scaled)

    print(json.dumps({k: v for k, v in summary.items() if k != "final_labels"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
