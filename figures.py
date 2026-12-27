import argparse
import csv
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import ROOT

ZH = {"crazing": "龟裂", "inclusion": "夹杂", "patches": "斑块", "pitted_surface": "麻点",
      "rolled-in_scale": "轧入氧化皮", "scratches": "划痕"}
PALETTE = {"ResNet12": "#64748b", "MAML": "#bf5934", "Cal-weighted": "#12796a"}


def figures(out):
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "Noto Sans CJK SC", "SimHei", "DejaVu Sans"]
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.unicode_minus": False, "figure.dpi": 130})
    figdir = out / "figures"
    figdir.mkdir(exist_ok=True)
    with (out / "summary.csv").open(encoding="utf-8-sig") as f:
        rows = {(r["dataset"], int(r["shot"]), r["condition"], r["method"]):
                (100 * float(r["accuracy"]), 100 * float(r["ci95"])) for r in csv.DictReader(f)}
    def finish(fig, name):
        fig.savefig(figdir / name, dpi=190, bbox_inches="tight", facecolor="white")
        plt.close(fig)
    def style(ax):
        ax.grid(axis="y", color="#dddddd", lw=.6)
        ax.set_axisbelow(True)
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.3), sharey=True, layout="constrained")
    for ax, ds, title in zip(axes, ("test", "neu"), ("mini-ImageNet 测试类", "NEU 带钢缺陷")):
        for j, (method, color) in enumerate(PALETTE.items()):
            pts = [rows[ds, k, "clean", method] for k in (1, 5)]
            ax.bar(np.arange(2) + (j - 1) * .23, [a for a, _ in pts], .22, yerr=[b for _, b in pts],
                   capsize=2, color=color, label=method)
        ax.set(xticks=[0, 1], xticklabels=["每类 1 张", "每类 5 张"], ylim=(0, 100), title=title)
        style(ax)
    axes[0].set_ylabel("准确率（%）")
    axes[1].legend(fontsize=8, loc="upper left")
    finish(fig, "benchmark.png")

    cm = np.load(out / "neu_confusions.npz")
    names = cm["names"].tolist()
    scratch = names.index("scratches")
    conds = ["contrast_025", "contrast_050", "contrast_075", "clean"]
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.2), sharey=True, layout="constrained")
    for method, color in PALETTE.items():
        acc, recall = [], []
        for cond in conds:
            acc.append(rows["neu", 5, cond, method][0])
            m = cm[f"{method}__5__{cond}"]
            recall.append(100 * m[scratch, scratch] / m[scratch].sum())
        for ax, values in zip(axes, (acc, recall)):
            ax.plot([.25, .5, .75, 1], values, marker="o", lw=2, label=method, color=color)
    for ax, title in zip(axes, ("五类任务平均准确率", "划痕召回率")):
        ax.set(title=title, xticks=[.25, .5, .75, 1], xlabel="查询图对比度系数", ylim=(0, 102))
        style(ax)
    axes[0].set_ylabel("百分比（%）")
    axes[1].legend(fontsize=8, loc="lower right")
    finish(fig, "contrast.png")

    order = ["ResNet12", "Align-only", "Cal-only", "Cal-equal", "Cal-weighted", "NoAlign-full"]
    fig, ax = plt.subplots(figsize=(7.9, 3.0), layout="constrained")
    for j, (ds, cond, title, color) in enumerate([("test", "clean", "mini-ImageNet 原图", "#405f80"),
                                                  ("neu", "clean", "NEU 原图", "#137869"),
                                                  ("neu", "contrast_050", "NEU 对比度 0.50", "#b76134")]):
        pts = [rows[ds, 5, cond, m] for m in order]
        ax.errorbar(np.arange(len(order)) + (j - 1) * .12, [a for a, _ in pts], yerr=[b for _, b in pts],
                    fmt="o", capsize=2, color=color, label=title)
    ax.set(xticks=np.arange(len(order)), xticklabels=order, ylabel="五样本准确率（%）", ylim=(0, 105))
    ax.legend(ncol=3, loc="lower center", fontsize=8)
    style(ax)
    finish(fig, "ablation.png")

    fig, axes = plt.subplots(1, 2, figsize=(8.9, 3.5), layout="constrained")
    for ax, cond, title in zip(axes, ("clean", "contrast_025"), ("原图", "对比度 0.25")):
        m = cm[f"Cal-weighted__5__{cond}"]
        norm = m / m.sum(1, keepdims=True) * 100
        ax.imshow(norm, vmin=0, vmax=100, cmap="Blues")
        labs = [ZH.get(s, s) for s in names]
        ax.set(xticks=range(6), yticks=range(6), xticklabels=labs, yticklabels=labs,
               title=title, xlabel="预测类别", ylabel="真实类别")
        ax.tick_params(axis="x", labelrotation=30, labelsize=8)
        for i, j in np.ndindex(6, 6):
            ax.text(j, i, f"{norm[i,j]:.0f}", ha="center", va="center",
                    color="white" if norm[i,j] > 53 else "#1e293b", fontsize=8)
    finish(fig, "confusion.png")

    cfg = json.loads((out / "config.json").read_text())
    folder = ROOT / "data" / f"images_{cfg['size']}"
    images = np.load(folder / "neu_query.npy", mmap_mode="r")
    data = np.load(folder / "neu_query_labels.npz")
    fig, axes = plt.subplots(2, 6, figsize=(8.6, 3), layout="constrained")
    for i, name in enumerate(data["names"]):
        a = images[np.flatnonzero(data["y"] == i)[0]].astype(float) / 255.
        for row, contrast in enumerate((1., .25)):
            ax = axes[row, i]
            ax.imshow(np.clip(a.mean() + contrast * (a - a.mean()), 0, 1))
            ax.set_xticks([])
            ax.set_yticks([])
            if row == 0:
                ax.set_title(ZH.get(name, name))
            if i == 0:
                ax.set_ylabel("原图" if row == 0 else "对比度 0.25")
    finish(fig, "steel_examples.png")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="results/classroom")
    figures(ROOT / p.parse_args().out)
