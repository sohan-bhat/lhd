"""Scores LHD on the saved runs of every bug, by the rules in docs/rules.md."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import mannwhitneyu

from lhd.baseline import SIGNALS, SIGNALS_V2, healthy_band
from lhd.replay import replay

MARGIN, FLOOR, PATIENCE = 0.5, 0.05, 3
METHODS = ("lhd", "four_signal", "accuracy")
FIELDS = ("library", "symptom", "kind", "defect", "fix", "data", "scale")


def about(path: Path) -> dict:
    """The title and the fields at the top of a bug program."""
    lines = path.read_text().split('"""')[1].strip().splitlines()
    found = {"title": lines[0].strip()}
    for line in lines[1:]:
        name, _, value = line.strip().partition(" ")
        if name in FIELDS:
            found[name] = value.strip()
    return found


def first_search(data: Path) -> set[str]:
    """The programs from the posts of the first search, where every post was read."""
    return {"so_" + row["question"] for row in csv.DictReader(open(data / "posts.csv"))}


def finite(run: dict) -> bool:
    """Whether every signal and score of a run is a finite number."""
    return all(math.isfinite(e["val_accuracy"]) and e["val_accuracy"] > -1e30
               and all(math.isfinite(v) for s in e["layers"].values() for k, v in s.items() if v is not None)
               for e in run["history"])


def accuracy_epoch(history: list[dict], lowest: np.ndarray) -> int | None:
    """The first epoch where the score was below the lowest healthy value for three epochs in a row."""
    streak = 0
    for i, entry in enumerate(history):
        value = entry["val_accuracy"]
        streak = streak + 1 if not value >= lowest[i] else 0
        if streak >= PATIENCE:
            return entry["epoch"]
    return None


def reports(run: dict, bands: dict, lowest: np.ndarray) -> dict:
    """What each method reports for one run."""
    found = {}
    for method in ("lhd", "four_signal"):
        report = replay(run["history"], bands[method], MARGIN, FLOOR, PATIENCE)
        found[method] = {k: report[k] for k in ("epoch", "layer", "cause", "signals")} if report else None
    epoch = accuracy_epoch(run["history"], lowest)
    found["accuracy"] = {"epoch": epoch} if epoch else None
    return found


def score(runs: list[dict]) -> dict:
    """Everything the tables need for one bug."""
    errors = [r["error"] for r in runs if "error" in r]
    if errors:
        return {"status": "error", "note": errors[0]}
    by = {role: [r for r in runs if r["role"] == role] for role in ("calibration", "healthy", "bug")}
    fixed = by["calibration"] + by["healthy"]
    if any(r["layers"] != fixed[0]["layers"] for r in runs):
        return {"status": "layers differ"}
    if any(len(r["history"]) != len(fixed[0]["history"]) for r in runs):
        return {"status": "epochs differ"}
    if not all(finite(r) for r in fixed):
        return {"status": "fixed program diverged"}
    last = {role: [r["history"][-1]["val_accuracy"] for r in rows] for role, rows in by.items()}
    good, bad = last["calibration"] + last["healthy"], [v if math.isfinite(v) else -1e30 for v in last["bug"]]
    p = 1.0 if len(set(good + bad)) == 1 else float(mannwhitneyu(bad, good, alternative="less").pvalue)
    result = {"fixed_score": float(np.median(good)), "bug_score": float(np.median(bad)), "p": p,
              "epochs": len(fixed[0]["history"]), "layers": len(fixed[0]["layers"]), "last_layer": list(fixed[0]["layers"])[-1]}
    result["same_steps"] = all(r["steps"] == fixed[0]["steps"] for r in by["bug"])
    histories = [r["history"] for r in by["calibration"]]
    result["seeds_differ"] = any([(e["val_accuracy"], e["layers"]) for e in h] != [(e["val_accuracy"], e["layers"]) for e in histories[0]] for h in histories)
    bands = {"lhd": healthy_band(histories, SIGNALS_V2), "four_signal": healthy_band(histories, SIGNALS)}
    lowest = np.min([[e["val_accuracy"] for e in h] for h in histories], axis=0)
    found = {role: [reports(r, bands, lowest) for r in by[role]] for role in ("healthy", "bug")}
    for method in METHODS:
        hits = [r[method] for r in found["bug"] if r[method]]
        result[f"{method}_runs"] = len(hits)
        result[f"{method}_epoch"] = float(np.median([h["epoch"] for h in hits])) if hits else None
        result[f"{method}_false"] = sum(bool(r[method]) for r in found["healthy"])
    causes = [r["lhd"]["cause"] for r in found["bug"] if r["lhd"]]
    result["cause"] = max(sorted(set(causes)), key=causes.count) if causes else ""
    places = [r["lhd"]["layer"] for r in found["bug"] if r["lhd"]]
    result["layer"] = max(sorted(set(places)), key=places.count) if places else ""
    return {"status": "reproduced" if p < 0.05 else "not reproduced", **result}


def detected(rows: list[dict]) -> dict:
    """The number of bugs that each method detects."""
    return {"bugs": len(rows), **{m: sum(r[f"{m}_runs"] >= 3 for r in rows) for m in METHODS}}


def groups(rows: list[dict], name) -> dict:
    """The detected bugs of every group, with the largest group first."""
    found = {}
    for row in rows:
        found.setdefault(name(row), []).append(row)
    return {k: detected(v) for k, v in sorted(found.items(), key=lambda pair: (-len(pair[1]), pair[0]))}


def library(row: dict) -> str:
    """The library of the post."""
    name = row["library"].split(", rebuilt")[0]
    return next((k for k in ("Keras", "TensorFlow", "PyTorch") if k in name), "Other")


def compare(good: list[dict]) -> dict:
    """LHD next to the accuracy baseline, for the bugs that one method or both methods detect."""
    seen = [(r["lhd_runs"] >= 3, r["accuracy_runs"] >= 3) for r in good]
    both = [r for r, pair in zip(good, seen) if all(pair)]
    return {"both": len(both), "only_lhd": seen.count((True, False)), "only_accuracy": seen.count((False, True)), "neither": seen.count((False, False)),
            "lhd_earlier": sum(r["lhd_epoch"] < r["accuracy_epoch"] for r in both),
            "same_epoch": sum(r["lhd_epoch"] == r["accuracy_epoch"] for r in both),
            "lhd_later": sum(r["lhd_epoch"] > r["accuracy_epoch"] for r in both)}


def markdown(summary: dict) -> str:
    """The results tables of the README."""
    n, runs = summary["bugs"], summary["faulty_runs"]
    lines = [f"| {n} reproduced bugs | LHD | Four-signal variant | Accuracy baseline |", "|---|---|---|---|"]
    for title, key, total in (("Bugs detected", "detected_bugs", n), ("Runs with the bug detected", "detected_runs", runs),
                              ("False positives in healthy runs", "false_positives", summary["healthy_runs"]),
                              ("Median detection epoch", "median_epoch", None)):
        cells = [summary[m][key] for m in METHODS]
        shown = [f"{c:,} of {total:,} ({c / total:.0%})" if total else f"{c:g}" for c in cells]
        lines.append(f"| {title} | " + " | ".join(shown) + " |")
    for title, key in (("Bugs detected in the first search", "first_search"),
                       ("Programs detected although the score was not lower", "not_reproduced")):
        part = summary[key]
        if part["bugs"]:
            shown = [f"{part[m]} of {part['bugs']} ({part[m] / part['bugs']:.0%})" for m in METHODS]
            lines.append(f"| {title} | " + " | ".join(shown) + " |")
    for title, key in (("Kind of bug", "kinds"), ("Library", "libraries")):
        lines += ["", f"| {title} | Bugs | LHD | Four-signal variant | Accuracy baseline |", "|---|---|---|---|---|"]
        for name, part in summary[key].items():
            lines.append(f"| {name[:1].upper() + name[1:]} | {part['bugs']} | " + " | ".join(str(part[m]) for m in METHODS) + " |")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--bugs", type=Path, default=Path("bugs"))
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for path in sorted(args.bugs.glob("*.py")):
        saved = args.runs / f"{path.stem}.json.gz"
        runs = json.load(gzip.open(saved, "rt")) if saved.exists() else []
        outcome = score(runs) if len(runs) == 30 else {"status": "no runs"}
        rows.append({"bug": path.stem, **about(path), **outcome})
    names = list(dict.fromkeys(k for row in rows for k in row))
    with open(args.out / "bugs.csv", "w", newline="") as f:
        table = csv.DictWriter(f, names)
        table.writeheader()
        table.writerows(rows)
    good = [r for r in rows if r["status"] == "reproduced"]
    summary = {"programs": len(rows), "status": {s: sum(r["status"] == s for r in rows) for s in sorted({r["status"] for r in rows})},
               "bugs": len(good), "faulty_runs": 5 * len(good), "healthy_runs": 5 * len(good)}
    for method in METHODS:
        summary[method] = {
            "detected_bugs": sum(r[f"{method}_runs"] >= 3 for r in good),
            "detected_runs": sum(r[f"{method}_runs"] for r in good),
            "false_positives": sum(r[f"{method}_false"] for r in good),
            "median_epoch": float(np.median([r[f"{method}_epoch"] for r in good if r[f"{method}_epoch"]])) if good else None}
    summary["lhd_and_accuracy"] = compare(good)
    summary["not_reproduced"] = detected([r for r in rows if r["status"] == "not reproduced"])
    summary["same_steps"] = detected([r for r in good if r["same_steps"]])
    summary["seeds_differ"] = detected([r for r in good if r["seeds_differ"]])
    first = first_search(args.data)
    summary["first_search"] = detected([r for r in good if r["bug"] in first])
    summary["kinds"] = groups(good, lambda r: r.get("kind", "other"))
    summary["libraries"] = groups(good, library)
    found = [r for r in good if r["lhd_runs"] >= 3]
    summary["diagnoses"] = {c: sum(r["cause"] == c for r in found) for c in sorted({r["cause"] for r in found})}
    last = [r for r in good if r.get("kind") == "last activation"]
    summary["last_activation"] = {"bugs": len(last), "detected_bugs": sum(r["lhd_runs"] >= 3 for r in last),
                                  "last_layer_named": sum(r["lhd_runs"] >= 3 and r["layer"] == r["last_layer"] for r in last)}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    (args.out / "table.md").write_text(markdown(summary) if good else "")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
