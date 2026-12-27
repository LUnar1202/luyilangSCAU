"""Download the two public archives and build a verified, class-disjoint image bank."""
import argparse
import csv
import hashlib
import io
import json
import time
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data/raw"
URL = "https://www.kaggle.com/api/v1/datasets/download/"
SPLITS = "https://raw.githubusercontent.com/twitter-research/meta-learning-lstm/master/data/miniImagenet/"


def obtain(name, url):
    target = RAW / name
    if target.is_file() and target.stat().st_size:
        return target
    partial = target.with_suffix(target.suffix + ".part")
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url, timeout=120) as source, partial.open("wb") as out:
                while block := source.read(1024 * 1024):
                    out.write(block)
            partial.replace(target)
            return target
        except OSError:
            if attempt == 2:
                raise
            time.sleep(2)


def store(folder, split, archive, entries, size, seen):
    names = sorted({label for _, label in entries})
    lookup = {name: i for i, name in enumerate(names)}
    images, labels, ids = [], [], []
    dropped = 0
    for path, label in entries:
        with Image.open(io.BytesIO(archive.read(path))) as im:
            rgb = im.convert("RGB")
            digest = hashlib.sha256(rgb.tobytes()).digest()
            if digest in seen:
                dropped += 1
                continue
            seen.add(digest)
            images.append(np.asarray(rgb.resize((size, size), Image.Resampling.BILINEAR)))
        labels.append(lookup[label])
        ids.append(path)
    np.save(folder / (split + ".npy"), np.stack(images))
    np.savez(folder / (split + "_labels.npz"), y=labels, names=names, ids=ids)
    return dict(original=len(entries), kept=len(images), duplicates_removed=dropped,
                classes=names, counts=np.bincount(labels).tolist())


def prepare(size):
    RAW.mkdir(parents=True, exist_ok=True)
    folder = ROOT / "data" / f"images_{size}"
    folder.mkdir(exist_ok=True)
    archives = {"mini.zip": "arjun2000ashok/miniimagenet", "neu.zip": "kaustubhdikshit/neu-surface-defect-database"}
    files = {name: obtain(name, URL + source) for name, source in archives.items()}
    manifest = {"size": size, "sources": archives, "sha256": {}, "splits": {}}
    mini_classes, seen = set(), set()
    with zipfile.ZipFile(files["mini.zip"]) as z:
        paths = {Path(p).name: p for p in z.namelist() if p.lower().endswith(".jpg")}
        for split, count in (("train", 64), ("val", 16), ("test", 20)):
            p = obtain(split + ".csv", SPLITS + split + ".csv")
            with p.open(encoding="utf-8-sig", newline="") as stream:
                entries = [(paths[r["filename"]], r["label"]) for r in csv.DictReader(stream)]
            classes = {label for _, label in entries}
            if len(entries) != count * 600 or len(classes) != count or classes & mini_classes:
                raise ValueError("Unexpected mini-ImageNet split: " + split)
            mini_classes.update(classes)
            manifest["splits"][split] = store(folder, split, z, entries, size, seen)
            print(split, len(entries), flush=True)
    seen = set()
    with zipfile.ZipFile(files["neu.zip"]) as z:
        for source, split in (("train", "neu_support"), ("validation", "neu_query")):
            paths = sorted(p for p in z.namelist() if f"/{source}/images/" in p and p.lower().endswith(".jpg"))
            entries = [(p, Path(p).parent.name) for p in paths]
            if len(paths) != (1440 if source == "train" else 360) or len({y for _, y in entries}) != 6:
                raise ValueError("Unexpected NEU archive structure")
            manifest["splits"][split] = store(folder, split, z, entries, size, seen)
    for p in [*files.values(), *(RAW / (s + ".csv") for s in ("train", "val", "test"))]:
        with p.open("rb") as stream:
            manifest["sha256"][p.name] = hashlib.file_digest(stream, "sha256").hexdigest()
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", type=int, default=48)
    prepare(parser.parse_args().size)
