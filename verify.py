"""Audit protocol, independent episode aggregates, confusion counts and export parity."""
import argparse
import csv
import json
from collections import defaultdict

import numpy as np
from common import ROOT, Bank, save_json


def audit(out):
    cfg = json.loads((out / "config.json").read_text())
    meta = json.loads((out / "evaluation.json").read_text())
    folder = ROOT / "data" / f"images_{cfg['size']}"
    manifest = json.loads((folder / "manifest.json").read_text())["splits"]
    class_sets = [set(manifest[k]["classes"]) for k in ("train", "val", "test")]
    assert list(map(len, class_sets)) == [64, 16, 20] and len(set.union(*class_sets)) == 100
    bank_s = Bank(folder, "neu_support")
    bank_q = Bank(folder, "neu_query")
    assert set(bank_s.ids).isdisjoint(bank_q.ids)
    total = 0
    with np.load(out / "episode_indices.npz") as f:
        for ds in ("val", "test", "neu"):
            s_bank = bank_s if ds == "neu" else Bank(folder, ds)
            q_bank = bank_q if ds == "neu" else s_bank
            for k in (1, 5):
                classes, supports, queries = (f[f"{ds}_{k}_{name}"] for name in ("classes", "support", "query"))
                assert len(classes) == (min(meta["episodes"], 40) if ds == "val" else meta["episodes"])
                for c, s, q in zip(classes, supports, queries):
                    assert len(set(c)) == 5 and s.shape == (5, k) and q.shape == (5, meta["query_per_class"])
                    assert np.all(s_bank.y[s] == c[:, None]) and np.all(q_bank.y[q] == c[:, None])
                    assert len(np.unique(s)) == s.size and len(np.unique(q)) == q.size
                    if ds != "neu":
                        assert not np.intersect1d(s, q).size
                    total += 1
    def read(name):
        with (out / name).open(encoding="utf-8-sig") as f:
            return list(csv.DictReader(f))
    groups = defaultdict(dict)
    for r in read("episodes.csv"):
        key = tuple(r[i] for i in ("dataset", "shot", "condition", "method"))
        assert int(r["episode"]) not in groups[key]
        groups[key][int(r["episode"])] = float(r["accuracy"])
    with np.load(out / "neu_confusions.npz") as cms:
        for r in read("summary.csv"):
            ds, k, cond, m = key = tuple(r[i] for i in ("dataset", "shot", "condition", "method"))
            a = groups[key]
            assert len(a) == int(r["episodes"]) and set(a) == set(range(len(a)))
            assert abs(np.mean(list(a.values())) - float(r["accuracy"])) < 1e-8
            if ds == "neu":
                cm = cms[f"{m}__{k}__{cond}"]
                assert cm.sum() == len(a) * 5 * meta["query_per_class"]
                assert abs(cm.trace() / cm.sum() - float(r["accuracy"])) < 1e-8
    parity = json.loads((out / "edge/verification.json").read_text())
    assert parity["agreement"] == parity["samples"] == len(bank_q.y)
    required = ["benchmark", "contrast", "ablation", "confusion", "steel_examples"]
    assert all((out / "figures" / (n + ".png")).stat().st_size > 1000 for n in required)
    save_json(out / "audit.json", dict(status="passed", checked_tasks=total, checked_groups=len(groups),
              onnx_parity_samples=parity["samples"], verified_figures=len(required)))
    print("Audit passed:", total, "tasks,", len(groups), "method/condition groups")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="results/classroom")
    audit(ROOT / p.parse_args().out)
