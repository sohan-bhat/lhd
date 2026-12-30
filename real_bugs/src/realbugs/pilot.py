"""Lists the final scores of the pilot runs and the programs that need another look.

LHD's reports are never computed here, so a program cannot change because of LHD's results.
"""

import gzip
import json
import math
import sys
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


def main(folder: Path) -> None:
    states = {}
    for path in sorted(folder.rglob("*.json.gz")):
        state, good, bad, slowest = look(json.load(gzip.open(path, "rt")))
        states.setdefault(state.split(",")[0], []).append(path)
        text = [" ".join(f"{v:.4g}" for v in values) for values in (good, bad)]
        print(f"{path.name[:-8]:14} {state} | fixed {text[0]} | bug {text[1]} | {slowest:.0f} s")
    print({state: len(paths) for state, paths in states.items()})


if __name__ == "__main__":
    main(Path(sys.argv[1]))
