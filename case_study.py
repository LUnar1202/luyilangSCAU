"""Locate the first paired failure on a scratch in the recorded 5-shot NEU tasks."""
import argparse
import json
import zipfile
from PIL import Image

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from common import ROOT, Bank, save_json, setup
from evaluate import load_net
from figures import ZH
from models import SUPPORT_VIEWS, classify, light, task_classifier


@torch.no_grad()
def illustrate(out):
    device = setup(2026)
    cfg = json.loads((out / "config.json").read_text())
    folder = ROOT / "data" / f"images_{cfg['size']}"
    s_bank, q_bank = Bank(folder, "neu_support"), Bank(folder, "neu_query")
    net = load_net(out, "aligned", device)
    ids = np.load(out / "episode_indices.npz")
    ref = np.load(out / "aligned_prior.npz")
    prior = [torch.from_numpy(ref[k]).to(device) for k in ("mean","var")]
    for ep, (classes, support, query) in enumerate(zip(*(ids["neu_5_" + name] for name in ("classes","support","query")))):
        hits = np.where(classes == q_bank.names.index("scratches"))[0]
        if not len(hits):
            continue
        local = int(hits[0])
        x = s_bank.batch(support.ravel(), device)
        views = torch.stack([net.encode(light(x, *t)) for t in SUPPORT_VIEWS], 1)
        state = task_classifier(views.reshape(5,5,3,-1), *prior)
        q = q_bank.batch(query[local], device)
        low = light(q, contrast=.25)
        a, b = [classify(net.encode(im), state).cpu().numpy() for im in (q, low)]
        changes = np.flatnonzero((a.argmax(1) == local) & (b.argmax(1) != local))
        if not len(changes):
            continue
        i = int(changes[0])
        names = [q_bank.names[c] for c in classes]
        save_json(out / "case_study.json", dict(episode=ep, image=str(q_bank.ids[query[local,i]]), classes=names,
                  actual="scratches", clean=names[int(a[i].argmax())], contrast_025=names[int(b[i].argmax())],
                  clean_scores=a[i].tolist(), low_scores=b[i].tolist()))
        plt.rcParams["font.sans-serif"] = ["Microsoft YaHei","Noto Sans CJK SC","DejaVu Sans"]
        plt.rcParams["axes.unicode_minus"] = False
        fig, axes = plt.subplots(1, 3, figsize=(8.4,2.6), width_ratios=[1,1,1.9], layout="constrained")
        clean_preview = q[i].permute(1,2,0).cpu().numpy()
        archive = ROOT / "data/raw/neu.zip"
        if archive.is_file():
            with zipfile.ZipFile(archive) as data, data.open(str(q_bank.ids[query[local,i]])) as src, Image.open(src) as original:
                clean_preview = np.asarray(original.convert("RGB"), dtype=np.float32) / 255.
        mean = float(q[i].mean())
        low_preview = np.clip(mean + (clean_preview-mean)*.25, 0, 1)
        for ax, im, title in zip(axes[:2], (clean_preview,low_preview), ("原图预览","对比度 0.25")):
            ax.imshow(im)
            ax.set_title(title)
            ax.axis("off")
        y = np.arange(5)
        axes[2].barh(y-.17, a[i], height=.33, color="#137869", label="原图")
        axes[2].barh(y+.17, b[i], height=.33, color="#b76134", label="对比度 0.25")
        axes[2].set(yticks=y, yticklabels=[ZH[k] for k in names], xlim=(-1,1), xlabel="与类原型的余弦相似度")
        axes[2].legend(fontsize=7, loc="lower left")
        (out / "figures").mkdir(exist_ok=True)
        fig.savefig(out / "figures/case_study.png", dpi=190, bbox_inches="tight")
        plt.close(fig)
        return
    save_json(out / "case_study.json", dict(status="no qualifying example"))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="results/classroom")
    illustrate(ROOT / p.parse_args().out)
