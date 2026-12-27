"""Train on mini-ImageNet base classes only. Each completed stage is resumable."""
import argparse
import math
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.func import functional_call

from common import ROOT, Bank, episode, labels, save_csv, save_json, setup
from models import Network, adapt, align_loss, light


def checkpoint(path, model):
    tmp = path.with_suffix(".tmp")
    torch.save(model.state_dict(), tmp)
    tmp.replace(path)


def supervised(net, bank, nsteps, batch, strength, seed, device, stage, lr):
    rng = np.random.default_rng(seed)
    optimizer = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=.001)
    history = []
    for step in range(nsteps):
        idx = rng.integers(len(bank.y), size=batch)
        x = bank.batch(idx, device)
        y = torch.as_tensor(bank.y[idx], device=device)
        if rng.random() < .5:
            x = x.flip(-1)
        b, c = rng.uniform(.7, 1.3, 2)
        pair = torch.cat([x, light(x, b, c)])
        clean, changed = net.encode(pair).chunk(2)
        logits = net.head(torch.cat([clean, changed]))
        ce = F.cross_entropy(logits, y.repeat(2))
        alignment = align_loss(clean, changed)
        loss = ce + strength * alignment
        optimizer.param_groups[0]["lr"] = lr * (.2 + .8 * (1 + math.cos(math.pi * step / nsteps)) / 2)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 5.)
        optimizer.step()
        history.append(dict(step=step + 1, ce=ce.item(), alignment=alignment.item(),
                            accuracy=(logits.argmax(1) == y.repeat(2)).float().mean().item()))
        if (step + 1) % 100 == 0:
            print(stage, step + 1, round(np.mean([r["ce"] for r in history[-100:]]), 3), flush=True)
    return history


def meta_train(net, bank, cfg, device):
    rng = np.random.default_rng(cfg.seed + 3)
    opt = torch.optim.AdamW(net.parameters(), lr=.0005)
    rows = []
    for step in range(cfg.branch_steps):
        shot = 1 if step % 2 == 0 else 5
        _, s, q = episode(rng, bank, bank, shot, cfg.meta_query)
        params = adapt(net, bank.batch(s.ravel(), device), labels(shot, device), cfg.inner_lr, True)
        logits = functional_call(net, params, (bank.batch(q.ravel(), device),))
        y = labels(cfg.meta_query, device)
        loss = F.cross_entropy(logits, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 5.)
        opt.step()
        rows.append(dict(step=step + 1, ce=loss.item(), accuracy=(logits.argmax(1) == y).float().mean().item()))
        if (step + 1) % 50 == 0:
            print("maml", step + 1, flush=True)
    return rows


def run(cfg):
    device = setup(cfg.seed)
    out = ROOT / cfg.out
    out.mkdir(parents=True, exist_ok=True)
    folder = ROOT / "data" / f"images_{cfg.size}"
    if not (folder / "manifest.json").exists():
        raise FileNotFoundError("Run prepare.py first")
    bank = Bank(folder, "train")
    spec = dict(vars(cfg))
    config = out / "config.json"
    import json
    if config.exists() and json.loads(config.read_text(encoding="utf-8")) != spec:
        raise ValueError("Training configuration differs. Choose a new --out directory.")
    save_json(config, spec)
    for stage in ("shared", "baseline", "aligned", "maml"):
        path = out / (stage + ".pt")
        if path.exists():
            continue
        start = time.perf_counter()
        setup(cfg.seed)
        net = Network(64).to(device)
        if stage != "shared":
            net.load_state_dict(torch.load(out / "shared.pt", map_location=device, weights_only=True))
        if stage == "maml":
            net.head = torch.nn.Linear(net.head.in_features, 5).to(device)
            rows = meta_train(net, bank, cfg, device)
        else:
            shared = stage == "shared"
            rows = supervised(net, bank, cfg.pre_steps if shared else cfg.branch_steps, cfg.batch,
                              cfg.align if stage == "aligned" else 0., cfg.seed + (1 if shared else 2),
                              device, stage, .002 if shared else .001)
        save_csv(out / (stage + "_train.csv"), rows)
        print(stage, "seconds", round(time.perf_counter() - start, 2), flush=True)
        checkpoint(path, net)
    save_json(out / "environment.json", dict(torch=torch.__version__, device=str(device),
              accelerator=torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
              parameters=sum(p.numel() for p in Network(64).blocks.parameters())))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="results/classroom")
    p.add_argument("--size", type=int, default=48)
    p.add_argument("--pre-steps", type=int, default=800)
    p.add_argument("--branch-steps", type=int, default=240)
    p.add_argument("--batch", type=int, default=48)
    p.add_argument("--meta-query", type=int, default=5)
    p.add_argument("--inner-lr", type=float, default=.12)
    p.add_argument("--align", type=float, default=1.)
    p.add_argument("--seed", type=int, default=2026)
    run(p.parse_args())
