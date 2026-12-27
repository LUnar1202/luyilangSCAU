"""Evaluate all methods on identical episodes; retain class-level and paired evidence."""
import argparse
import json
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F
from torch.func import functional_call

from common import ROOT, Bank, episode, labels, save_csv, save_json, setup
from models import CONDITIONS, SUPPORT_VIEWS, Network, adapt, classify, light, task_classifier

VARIANTS = {
    "baseline": [("ResNet12", False, "original"), ("NoAlign-full", True, "weighted")],
    "aligned": [("Align-only", False, "original"), ("Cal-only", True, "original"),
                ("Cal-equal", True, "equal"), ("Cal-weighted", True, "weighted")],
}


def load_net(out, name, device):
    net = Network(5 if name == "maml" else 64).to(device)
    net.load_state_dict(torch.load(out / (name + ".pt"), weights_only=True, map_location=device))
    return net.eval()


@torch.no_grad()
def features(net, bank, idx, transform, device):
    vectors = []
    for chunk in np.array_split(idx, (len(idx) + 95) // 96):
        x = bank.batch(chunk, device)
        vectors.append(net.encode(light(x, *transform)).cpu())
    return torch.cat(vectors)


def cache(net, bank, idx, transform, device):
    vec = features(net, bank, idx, transform, device)
    result = torch.empty((len(bank.y), vec.shape[-1]))
    result[idx] = vec
    return result


def interval(values):
    a = np.asarray(values)
    return float(a.mean()), float(a.std(ddof=1) * 1.96 / np.sqrt(len(a)))


def run(out, n, qnum, task_seed=2026):
    if n < 2 or qnum < 1:
        raise ValueError("Evaluation requires >=2 episodes and >=1 query per class.")
    cfg = json.loads((out / "config.json").read_text())
    device = setup(cfg["seed"])
    folder = ROOT / "data" / f"images_{cfg['size']}"
    train = Bank(folder, "train")
    base_rng = np.random.default_rng(task_seed + 9)
    reference_ids = np.concatenate([base_rng.choice(g, 16, replace=False) for g in train.groups])
    models = {name: load_net(out, name, device) for name in (*VARIANTS, "maml")}
    priors = {}
    for name in VARIANTS:
        ref = features(models[name], train, reference_ids, (1, 1), device)
        priors[name] = (ref.mean(0), ref.var(0, unbiased=False))
        np.savez(out / (name + "_prior.npz"), mean=priors[name][0], var=priors[name][1], indices=reference_ids)

    scores, drift, all_plans, matrices = [], [], {}, {}
    for number, dataset in enumerate(("val", "test", "neu")):
        s_bank = Bank(folder, "neu_support" if dataset == "neu" else dataset)
        q_bank = Bank(folder, "neu_query") if dataset == "neu" else s_bank
        conditions = CONDITIONS if dataset == "neu" else {"clean": (1., 1.)}
        plans = {}
        for shot in (1, 5):
            rng = np.random.default_rng(task_seed + 1000 * (number + 1) + shot)
            plans[shot] = [episode(rng, s_bank, q_bank, shot, qnum)
                           for _ in range(min(n, 40) if dataset == "val" else n)]
            for j, field in enumerate(("classes", "support", "query")):
                all_plans[f"{dataset}_{shot}_{field}"] = np.stack([p[j] for p in plans[shot]])
        s_ids = np.unique(np.concatenate([s.ravel() for tasks in plans.values() for _, s, _ in tasks]))
        q_ids = np.unique(np.concatenate([q.ravel() for tasks in plans.values() for _, _, q in tasks]))
        def record(method, shot, ep, cond, classes, prediction):
            y = np.repeat(classes, qnum)
            pred = classes[np.asarray(prediction)]
            scores.append(dict(dataset=dataset, shot=shot, episode=ep, condition=cond,
                               method=method, accuracy=float(np.mean(y == pred))))
            if dataset == "neu":
                key = f"{method}__{shot}__{cond}"
                if key not in matrices:
                    matrices[key] = np.zeros((len(q_bank.names), len(q_bank.names)), dtype=np.int64)
                np.add.at(matrices[key], (y, pred), 1)

        for name, methods in VARIANTS.items():
            net = models[name]
            support = torch.stack([cache(net, s_bank, s_ids, t, device) for t in SUPPORT_VIEWS], 1)
            queries = {cond: cache(net, q_bank, q_ids, t, device) for cond, t in conditions.items()}
            if dataset == "neu":
                for cond, v in queries.items():
                    a, b = queries["clean"][q_ids], v[q_ids]
                    drift.append(dict(encoder=name, condition=cond, unique_queries=len(q_ids),
                                      cosine_drift=float((1 - F.cosine_similarity(a, b)).mean()),
                                      mean_shift=float((a.mean(0) - b.mean(0)).abs().mean()),
                                      std_shift=float((a.std(0) - b.std(0)).abs().mean())))
            for shot, tasks in plans.items():
                for ep, (classes, s, q) in enumerate(tasks):
                    for method, calibrated, update in methods:
                        state = task_classifier(support[s], *priors[name], calibrated, update)
                        for cond, v in queries.items():
                            pred = classify(v[q.ravel()], state).argmax(1).numpy()
                            record(method, shot, ep, cond, classes, pred)
        net = models["maml"]
        for shot, tasks in plans.items():
            for ep, (classes, s, q) in enumerate(tasks):
                params = adapt(net, s_bank.batch(s.ravel(), device), labels(shot, device), cfg["inner_lr"], False)
                with torch.no_grad():
                    x = q_bank.batch(q.ravel(), device)
                    for cond, t in conditions.items():
                        pred = functional_call(net, params, (light(x, *t),)).argmax(1).cpu().numpy()
                        record("MAML", shot, ep, cond, classes, pred)
            print("evaluated", dataset, shot, len(tasks), flush=True)
    save_csv(out / "episodes.csv", scores)
    save_csv(out / "feature_drift.csv", drift)
    np.savez_compressed(out / "episode_indices.npz", **all_plans)
    np.savez(out / "neu_confusions.npz", names=q_bank.names, **matrices)
    grouped = defaultdict(dict)
    for r in scores:
        key = (r["dataset"], r["shot"], r["condition"], r["method"])
        grouped[key][r["episode"]] = r["accuracy"]
    summary, paired = [], []
    for (dataset, shot, cond, method), episodes in grouped.items():
        mean, ci = interval(list(episodes.values()))
        row = dict(dataset=dataset, shot=shot, condition=cond, method=method, episodes=len(episodes))
        summary.append(dict(**row, accuracy=mean, ci95=ci))
        ref = grouped[(dataset, shot, cond, "Cal-weighted")]
        diff, dci = interval([ref[i] - episodes[i] for i in episodes])
        paired.append(dict(**row, weighted_minus_method=diff, ci95=dci))
    save_csv(out / "summary.csv", summary)
    save_csv(out / "paired.csv", paired)
    save_json(out / "evaluation.json", dict(episodes=n, query_per_class=qnum, ways=5, task_seed=task_seed,
                                            reference_per_base_class=16, support_views=SUPPORT_VIEWS,
                                            conditions=CONDITIONS))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="results/classroom")
    p.add_argument("--episodes", type=int, default=200)
    p.add_argument("--query", type=int, default=10)
    p.add_argument("--task-seed", type=int, default=2026)
    args = p.parse_args()
    run(ROOT / args.out, args.episodes, args.query, args.task_seed)
