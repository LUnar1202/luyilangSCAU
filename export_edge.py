"""Freeze one six-class NEU task and verify exported scores on held-out images."""
import argparse
import json
import zipfile

import numpy as np
import onnxruntime as ort
import torch
from torch import nn

from common import ROOT, Bank, save_csv, save_json, setup
from evaluate import features, load_net
from models import SUPPORT_VIEWS, classify, task_classifier


class FrozenTask(nn.Module):
    def __init__(self, encoder, state):
        super().__init__()
        self.encoder = encoder
        for name, value in zip(("mean", "scale", "prototypes"), state):
            self.register_buffer(name, value)

    def forward(self, images):
        return classify(self.encoder.encode(images), (self.mean, self.scale, self.prototypes))


def export(out):
    setup(0)
    device = torch.device("cpu")
    cfg = json.loads((out / "config.json").read_text())
    folder = ROOT / "data" / f"images_{cfg['size']}"
    bank, query = Bank(folder, "neu_support"), Bank(folder, "neu_query")
    rng = np.random.default_rng(cfg["seed"] + 80)
    idx = np.stack([rng.choice(g, 5, replace=False) for g in bank.groups])
    net = load_net(out, "aligned", device)
    views = torch.stack([features(net, bank, idx.ravel(), t, device) for t in SUPPORT_VIEWS], 1)
    with np.load(out / "aligned_prior.npz") as f:
        prior = [torch.from_numpy(f[k]) for k in ("mean", "var")]
    state = task_classifier(views.reshape(len(idx), 5, len(SUPPORT_VIEWS), -1), *prior)
    wrapper = FrozenTask(net, state).eval()
    edge = out / "edge"
    edge.mkdir(exist_ok=True)
    path = edge / "steel_resnet12.onnx"
    sample = query.batch(np.array([0]), device)
    torch.onnx.export(wrapper, (sample,), str(path), opset_version=17,
                      input_names=["images"], output_names=["scores"],
                      dynamic_axes={"images": {0: "batch"}, "scores": {0: "batch"}})
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    sess = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
    max_error, agreement, correct, rows = 0., 0, 0, []
    for ids in np.array_split(np.arange(len(query.y)), 12):
        x = query.batch(ids, device)
        with torch.no_grad():
            a = wrapper(x).numpy()
        b = sess.run(None, {"images": x.numpy()})[0]
        max_error = max(max_error, float(np.abs(a - b).max()))
        agreement += int((a.argmax(1) == b.argmax(1)).sum())
        correct += int((query.y[ids] == b.argmax(1)).sum())
        for i, pred in zip(ids, b.argmax(1)):
            rows.append(dict(image=query.ids[i], actual=query.names[query.y[i]], predicted=query.names[pred]))
    if max_error > 1e-4 or agreement != len(query.y):
        raise RuntimeError(f"ONNX verification failed: max diff {max_error}, agreement {agreement}/{len(query.y)}")
    demo_rows = {"example.jpg": rows[0]}
    first_correct = next((r for r in rows if r["actual"] == r["predicted"]), None)
    if first_correct:
        demo_rows["example_correct.jpg"] = first_correct
    with zipfile.ZipFile(ROOT / "data/raw/neu.zip") as z:
        for filename, row in demo_rows.items():
            (edge / filename).write_bytes(z.read(row["image"]))
    save_csv(edge / "support.csv", [dict(label=bank.names[c], image=bank.ids[i]) for c, row in enumerate(idx) for i in row])
    save_csv(edge / "predictions.csv", rows)
    chinese = dict(crazing="龟裂", inclusion="夹杂", patches="斑块", pitted_surface="麻点", scratches="划痕")
    chinese["rolled-in_scale"] = "轧入氧化皮"
    save_json(edge / "labels.json", dict(classes=bank.names, chinese=chinese, size=cfg["size"], examples=demo_rows))
    save_json(edge / "verification.json", dict(samples=len(query.y), accuracy=correct / len(query.y),
              max_score_error=max_error, agreement=agreement, model_bytes=path.stat().st_size))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="results/classroom")
    export(ROOT / p.parse_args().out)
