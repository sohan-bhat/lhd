"""Lists the final scores of the pilot runs and the programs that need another look.

LHD's reports are never computed here, so a program cannot change because of LHD's results.
"""

import argparse
import csv
import gzip
import json
import math
from pathlib import Path


def look(rows: list[dict]) -> tuple[str, list, list, float]:
    """The state of one program, the final scores with the fix and with the bug, and the slowest run."""
    slowest = max(r["seconds"] for r in rows)
    errors = [r["error"] for r in rows if "error" in r]
    if errors:
        return f"error, {errors[0]}", [], [], slowest
    last = {fixed: sorted(r["history"][-1]["val_accuracy"] for r in rows if r["fixed"] == fixed) for fixed in (True, False)}
    good, bad = last[True], [v if math.isfinite(v) else -1e30 for v in last[False]]
    if not all(math.isfinite(v) and v > -1e30 for v in good):
        state = "fixed program diverged"
    elif max(bad) < min(good):
        state = "ok"
    elif sorted(bad)[len(bad) // 2] < good[len(good) // 2]:
        state = "scores overlap"
    else:
        state = "no difference"
    if slowest > 60:
        state += ", slow"
    return state, good, bad, slowest


def main(folders: list[Path], out: Path | None) -> None:
    """Later folders replace earlier ones, because a corrected program gets a second pilot."""
    found = {}
    for folder in folders:
        for path in sorted(folder.rglob("*.json.gz")):
            state, good, bad, slowest = look(json.load(gzip.open(path, "rt")))
            text = [" ".join(f"{v:.4g}" for v in values) for values in (good, bad)]
            found[path.name[:-8]] = (state, *text, round(slowest))
    states = {}
    for name, (state, good, bad, slowest) in sorted(found.items()):
        states[state.split(",")[0]] = states.get(state.split(",")[0], 0) + 1
        if out is None:
            print(f"{name:14} {state} | fixed {good} | bug {bad} | {slowest} s")
    if out is not None:
        found = {name: row for name, row in found.items() if Path("bugs", f"{name}.py").exists()}  # a program can be removed
        with open(out, "w", newline="") as f:
            table = csv.writer(f)
            table.writerow(["program", "state", "fixed_scores", "bug_scores", "seconds"])
            table.writerows((name, *row) for name, row in sorted(found.items()))
    print(len(found), "programs", states)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, help="write a CSV file and print only the counts")
    args = parser.parse_args()
    main(args.folders, args.out)
