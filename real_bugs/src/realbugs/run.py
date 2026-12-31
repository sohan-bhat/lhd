"""Trains the bug programs and saves LHD's signals for every run.

Each bug gets 20 runs of the fixed program for the healthy ranges, 5 more runs of the fixed
program to count false positives, and 5 runs of the program with the bug.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import importlib.util
import json
import multiprocessing as mp
import re
import signal
import sys
import time
import traceback
from pathlib import Path

ROLES = {"calibration": (True, range(0, 20)), "healthy": (True, range(1000, 1005)), "bug": (False, range(2000, 2005))}
PILOT = {"pilot_fixed": (True, range(5000, 5003)), "pilot_bug": (False, range(6000, 6003))}
LIMIT = 300


def load(path: Path):
    """Import one bug program from the file."""
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def library(path: Path) -> str:
    """The library that the post uses, from the top of the program."""
    return re.search(r"^library\s+(.+)$", path.read_text(), re.M)[1]


def _late(signum, frame):
    raise TimeoutError(f"The run took longer than {LIMIT} seconds.")


def one(task: tuple) -> dict:
    """Train one run and return the history, or the error of a run that failed."""
    path, asked, role, fixed, seed = task
    result = {"bug": Path(path).stem, "role": role, "fixed": fixed, "seed": seed}
    start = time.perf_counter()
    signal.signal(signal.SIGALRM, _late)
    signal.alarm(LIMIT)
    try:
        import torch
        torch.set_num_threads(1)
        from realbugs import losses, versions
        from realbugs.kit import Run
        name = library(Path(path))
        result["losses"], old = losses.of(name, asked), versions.of(name, asked)
        result.update(old)
        losses.use(result["losses"])
        versions.use(old["old_gates"], old["old_steps"])
        run = Run(seed)
        load(Path(path)).program(fixed, run)
        if run.recorder is None or not run.recorder.history:
            raise RuntimeError("The program recorded no epoch.")
        result.update(history=_short(run.recorder.history), layers=run.adapter.shapes())
    except BaseException as problem:
        result["error"] = f"{type(problem).__name__}: {problem}"[:300]
        result["trace"] = traceback.format_exc()[-1500:]
    finally:
        signal.alarm(0)
    result["seconds"] = round(time.perf_counter() - start, 2)
    return result


def _short(history: list[dict]) -> list[dict]:
    """The history with six significant digits, to keep the files small."""
    def cut(value):
        if isinstance(value, dict):
            return {k: cut(v) for k, v in value.items()}
        return float(f"{value:.6g}") if isinstance(value, float) else value
    return [cut(entry) for entry in history]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bugs", type=Path, default=Path("bugs"))
    parser.add_argument("--credits", type=Path, default=Path("data/credits.csv"), help="the date of every post")
    parser.add_argument("--out", type=Path, default=Path("runs"))
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--only", nargs="*", help="names of bug programs, such as so_48187607")
    parser.add_argument("--pilot", action="store_true", help="three runs with and without the bug, on seeds that are never scored")
    args = parser.parse_args()
    files = sorted(args.bugs.glob("*.py"))
    files = [f for f in files if not args.only or f.stem in args.only][args.shard::args.shards]
    args.out.mkdir(parents=True, exist_ok=True)
    roles = PILOT if args.pilot else ROLES
    asked = {row["program"]: row["asked"] for row in csv.DictReader(open(args.credits))}
    tasks = [(str(f), asked[f.stem], role, fixed, seed) for f in files if not (args.out / f"{f.stem}.json.gz").exists()
             for role, (fixed, seeds) in roles.items() for seed in seeds]
    need = sum(len(seeds) for _, seeds in roles.values())
    done, bad = {}, 0
    with mp.get_context("spawn").Pool(args.workers, maxtasksperchild=60) as pool:
        for result in pool.imap(one, tasks):
            rows = done.setdefault(result["bug"], [])
            rows.append(result)
            if len(rows) == need:
                with gzip.open(args.out / f"{result['bug']}.json.gz", "wt") as f:
                    json.dump(rows, f)
                errors = [r["error"] for r in rows if "error" in r]
                bad += bool(errors)
                print(result["bug"], f"| {sum(r['seconds'] for r in rows) / need:.1f} s per run | fixed", _last(rows, True),
                      "| bug", _last(rows, False), f"| ERROR {errors[0]}" if errors else "", flush=True)
                del done[result["bug"]]
    print(len(files), "programs,", bad, "with an error")
    sys.exit(0)


def _last(rows: list[dict], fixed: bool) -> str:
    """The lowest, median and highest final score of the runs."""
    values = sorted(r["history"][-1]["val_accuracy"] for r in rows if r["fixed"] == fixed and "history" in r)
    return " ".join(f"{values[i]:.4g}" for i in (0, len(values) // 2, -1)) if values else "none"


if __name__ == "__main__":
    main()
