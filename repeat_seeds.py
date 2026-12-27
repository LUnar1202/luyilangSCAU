"""Repeat the classroom training budget on the identical test tasks and summarize seed variation."""
import argparse
import csv
import json
import subprocess
import sys

import numpy as np
from common import ROOT, save_csv


def repeat(primary, seeds):
    cfg = json.loads((primary / "config.json").read_text())
    ev = json.loads((primary / "evaluation.json").read_text())
    if len({cfg["seed"], *seeds}) != len(seeds) + 1:
        raise ValueError("Use independent training seeds")
    paths = [primary]
    for seed in seeds:
        output = primary.parent / f"repeat_{seed}"
        target = str(output.relative_to(ROOT))
        args = dict(cfg, seed=seed, out=target)
        command = [sys.executable, str(ROOT / "train.py")]
        for key, value in args.items():
            command.extend(["--" + key.replace("_", "-"), str(value)])
        subprocess.run(command, check=True)
        subprocess.run([sys.executable, str(ROOT / "evaluate.py"), "--out", target,
                        "--episodes", str(ev["episodes"]), "--query", str(ev["query_per_class"]),
                        "--task-seed", str(ev["task_seed"])], check=True)
        with np.load(primary / "episode_indices.npz") as a, np.load(output / "episode_indices.npz") as b:
            assert set(a.files) == set(b.files) and all(np.array_equal(a[k], b[k]) for k in a.files)
        paths.append(output)
    results, keys = {}, ("dataset", "shot", "condition", "method")
    for path in paths:
        seed = json.loads((path / "config.json").read_text())["seed"]
        with (path / "summary.csv").open(encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                results.setdefault(tuple(r[k] for k in keys), {})[str(seed)] = float(r["accuracy"])
    rows = []
    for key, by_seed in results.items():
        assert len(by_seed) == len(paths)
        values = list(by_seed.values())
        rows.append(dict(**dict(zip(keys, key)), **by_seed, mean=np.mean(values), sd=np.std(values, ddof=1)))
    save_csv(primary / "training_seeds.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="results/classroom")
    p.add_argument("--seeds", type=int, nargs="+", default=[2027, 2028])
    args = p.parse_args()
    repeat(ROOT / args.out, args.seeds)
