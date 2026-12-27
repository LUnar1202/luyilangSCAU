"""Standalone deployment entry point. Requires numpy, Pillow, onnxruntime and psutil."""
import argparse
import io
import json
import os
import platform
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import psutil
from PIL import Image


def cpu_name():
    if platform.system() == "Windows":
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    return platform.processor() or platform.machine()


def rgb_input(payload, size):
    with Image.open(io.BytesIO(payload)) as image:
        return model_input(image.convert("RGB"), size)


def model_input(rgb, size):
    pixels = np.asarray(rgb.resize((size, size), Image.Resampling.BILINEAR))
    return np.ascontiguousarray(pixels.transpose(2, 0, 1)[None], dtype=np.float32) / 255.


def run(edge, path, repeats, threads):
    metadata = json.loads((edge / "labels.json").read_text(encoding="utf-8"))
    image_path = (path or edge / "example.jpg").resolve()
    payload = image_path.read_bytes()
    proc = psutil.Process()
    initial = proc.memory_info().rss
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    start = time.perf_counter()
    session = ort.InferenceSession(str(edge / "steel_resnet12.onnx"), sess_options=options,
                                   providers=["CPUExecutionProvider"])
    load_ms = (time.perf_counter() - start) * 1000
    x = rgb_input(payload, metadata["size"])
    def predict(v):
        return session.run(None, {"images": v})[0][0]
    scores = predict(x)
    label = metadata["classes"][int(scores.argmax())]
    result = dict(label=label, label_zh=metadata.get("chinese", {}).get(label, label),
                  cosine_scores=dict(zip(metadata["classes"], map(float, scores))))
    examples = metadata.get("examples", {})
    if image_path.parent == edge.resolve() and image_path.name in examples:
        result["known_label"] = examples[image_path.name]["actual"]
    print(json.dumps(result, ensure_ascii=False))
    if repeats:
        for _ in range(20):
            predict(x)
        runtime, end_to_end = [], []
        for _ in range(repeats):
            start = time.perf_counter_ns()
            v = rgb_input(payload, metadata["size"])
            encoded = time.perf_counter_ns()
            predict(v)
            end = time.perf_counter_ns()
            runtime.append((end - encoded) / 1e6)
            end_to_end.append((end - start) / 1e6)
        memory = proc.memory_info()
        report = dict(platform=platform.platform(), cpu=cpu_name(), cpu_identifier=os.getenv("PROCESSOR_IDENTIFIER"),
                      ort=ort.__version__, threads=threads, batch=1, repeats=repeats, warmup=20,
                      model_load_ms=load_ms, inference_p50_ms=float(np.median(runtime)),
                      inference_p95_ms=float(np.percentile(runtime, 95)), decode_infer_p50_ms=float(np.median(end_to_end)),
                      decode_infer_p95_ms=float(np.percentile(end_to_end, 95)), rss_mib=memory.rss / 2**20,
                      rss_increase_mib=(memory.rss - initial) / 2**20,
                      peak_working_set_mib=getattr(memory, "peak_wset", 0) / 2**20 or None)
        (edge / "benchmark.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--edge", type=Path, default=Path(__file__).resolve().parent / "results/classroom/edge")
    p.add_argument("--image", type=Path)
    p.add_argument("--benchmark", type=int, default=0)
    p.add_argument("--threads", type=int, default=2)
    args = p.parse_args()
    run(args.edge, args.image, args.benchmark, args.threads)
