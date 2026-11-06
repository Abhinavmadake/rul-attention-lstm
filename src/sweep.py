import argparse
import itertools
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

from src.data import SUBSETS
from src.models import MODEL_NAMES

ROOT = Path(__file__).resolve().parent.parent


def run_job(job):
    subset, model, seed, tag, overrides = job
    command = [
        sys.executable, "-m", "src.train",
        "--subset", subset, "--model", model, "--seeds", str(seed),
        "--tag", tag, "--skip-existing", "--set", *overrides,
    ]
    environment = dict(os.environ, OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
    outcome = subprocess.run(command, cwd=ROOT, env=environment, capture_output=True, text=True)
    lines = outcome.stdout.strip().splitlines()
    print(lines[-1] if lines else f"{subset} {model} seed {seed}: skipped or empty", flush=True)
    if outcome.returncode != 0:
        print(outcome.stderr[-2000:], flush=True)
    return outcome.returncode


def main():
    parser = argparse.ArgumentParser(description="Run many (subset, model, seed) jobs in parallel")
    parser.add_argument("--subsets", nargs="+", default=SUBSETS)
    parser.add_argument("--models", nargs="+", default=MODEL_NAMES)
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--tag", default="main")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--set", dest="overrides", nargs="*", default=["train.device=cpu"])
    args = parser.parse_args()

    seeds = args.seeds or yaml.safe_load(open(ROOT / "configs" / "default.yaml"))["seeds"]
    jobs = [
        (subset, model, seed, args.tag, args.overrides)
        for subset, model, seed in itertools.product(args.subsets, args.models, seeds)
    ]
    with ThreadPoolExecutor(args.workers) as pool:
        failures = sum(1 for code in pool.map(run_job, jobs) if code != 0)
    print(f"finished {len(jobs)} jobs, {failures} failed", flush=True)
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
