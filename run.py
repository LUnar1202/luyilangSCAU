"""Run the full experiment from preparation through artifact validation."""
import argparse
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="results/classroom")
    p.add_argument("--size", type=int, default=48)
    p.add_argument("--pre-steps", type=int, default=800)
    p.add_argument("--branch-steps", type=int, default=240)
    p.add_argument("--episodes", type=int, default=200)
    p.add_argument("--query", type=int, default=10)
    p.add_argument("--seed", type=int, default=2026)
    args = p.parse_args()
    def execute(name, *params):
        subprocess.run([sys.executable, str(ROOT / name), *map(str, params)], cwd=ROOT, check=True)
    folder = ROOT / "data" / f"images_{args.size}"
    required = ["manifest.json"] + [s + suffix for s in ("train", "val", "test", "neu_support", "neu_query")
                                    for suffix in (".npy", "_labels.npz")]
    if not all((folder / name).is_file() for name in required):
        execute("prepare.py", "--size", args.size)
    execute("train.py", "--out", args.out, "--size", args.size, "--pre-steps", args.pre_steps,
            "--branch-steps", args.branch_steps, "--seed", args.seed)
    execute("evaluate.py", "--out", args.out, "--episodes", args.episodes, "--query", args.query)
    execute("export_edge.py", "--out", args.out)
    execute("edge_infer.py", "--edge", ROOT / args.out / "edge", "--benchmark", 200)
    execute("figures.py", "--out", args.out)
    execute("case_study.py", "--out", args.out)
    execute("verify.py", "--out", args.out)


if __name__ == "__main__":
    main()
