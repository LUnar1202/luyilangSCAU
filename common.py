import csv
import json
import random
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent


def save_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def save_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def setup(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class Bank:
    def __init__(self, folder, split):
        self.x = np.load(folder / (split + ".npy"), mmap_mode="r")
        with np.load(folder / (split + "_labels.npz")) as f:
            self.y, self.names, self.ids = f["y"], f["names"].tolist(), f["ids"]
        self.groups = [np.flatnonzero(self.y == i) for i in range(len(self.names))]

    def batch(self, idx, device):
        return torch.from_numpy(self.x[idx]).to(device).permute(0, 3, 1, 2).float().div_(255)


def episode(rng, bank, query_bank, shot, query):
    classes = rng.choice(len(bank.groups), 5, replace=False)
    supports, queries = [], []
    for c in classes:
        if bank is query_bank:
            picked = rng.choice(bank.groups[c], shot + query, replace=False)
            supports.append(picked[:shot])
            queries.append(picked[shot:])
        else:
            if bank.names != query_bank.names:
                raise ValueError("Support and query labels disagree")
            supports.append(rng.choice(bank.groups[c], shot, replace=False))
            queries.append(rng.choice(query_bank.groups[c], query, replace=False))
    return classes, np.stack(supports), np.stack(queries)


def labels(n, device):
    return torch.arange(5, device=device).repeat_interleave(n)
