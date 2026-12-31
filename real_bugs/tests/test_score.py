"""Scoring on made histories where the right answer is known."""

import csv
import gzip
import json
import sys

import numpy as np

from realbugs import score as module
from realbugs.score import accuracy_epoch, compare, detected, library, markdown, score


def history(rng, change=0.2, top=0.9, epochs=10):
    rows = []
    for e in range(1, epochs + 1):
        noise = 1 + 0.05 * rng.uniform(-1, 1)
        rows.append({"epoch": e, "val_accuracy": top * e / epochs * noise, "layers": {"fc": {
            "weight_change": change * noise, "weight_norm": 5 * noise, "grad_norm": 1 * noise,
            "dead_unit_fraction": 0.1 * noise, "never_fired_fraction": 0.05 * noise, "bias_change": 0.1}}})
    return rows


def runs(bug):
    rng = np.random.default_rng(0)
    made = [{"role": "calibration", "seed": s, "history": history(rng)} for s in range(20)]
    made += [{"role": "healthy", "seed": 1000 + s, "history": history(rng)} for s in range(5)]
    made += [{"role": "bug", "seed": 2000 + s, "history": history(rng, **bug)} for s in range(5)]
    return [{**r, "layers": {"fc": [[3, 3]]}, "steps": [8] * 10} for r in made]


def test_frozen_layer_is_detected_at_epoch_three():
    result = score(runs({"change": 0.0, "top": 0.5}))
    assert result["status"] == "reproduced" and result["lhd_runs"] == 5 and result["lhd_epoch"] == 3
    assert result["cause"] == "frozen_layer" and result["layer"] == "fc"
    assert result["lhd_false"] == result["accuracy_false"] == 0 and result["accuracy_runs"] == 5


def test_another_number_of_steps_is_found():
    made = runs({"top": 0.5})
    assert score(made)["same_steps"] is True
    assert score([*made[:-5], *({**r, "steps": [2] * 10} for r in made[-5:])])["same_steps"] is False


def test_equal_fixed_runs_are_found():
    made = runs({"top": 0.5})
    assert score(made)["seeds_differ"] is True
    assert score([{**r, "history": made[0]["history"]} if r["role"] != "bug" else r for r in made])["seeds_differ"] is False


def test_detected_needs_three_runs():
    rows = [{"lhd_runs": 3, "four_signal_runs": 2, "accuracy_runs": 5}, {"lhd_runs": 5, "four_signal_runs": 3, "accuracy_runs": 0}]
    assert detected(rows) == {"bugs": 2, "lhd": 2, "four_signal": 1, "accuracy": 1}


def test_equal_scores_are_not_reproduced():
    assert score(runs({}))["status"] == "not reproduced"


def test_problems_have_a_status():
    base = runs({"top": 0.5})
    assert score([*base[:-1], {**base[-1], "error": "ValueError: x"}])["status"] == "error"
    assert score([*base[:-1], {**base[-1], "layers": {"fc": [[3, 4]]}}])["status"] == "layers differ"
    base[0]["history"][2]["layers"]["fc"]["grad_norm"] = float("nan")
    assert score(base)["status"] == "fixed program diverged"


def test_nan_run_with_the_bug_counts_for_every_method():
    bad = runs({"top": 0.5})
    for r in bad[-5:]:
        for e in r["history"][1:]:
            e["val_accuracy"] = 0.0
            e["layers"]["fc"] = {k: float("nan") for k in e["layers"]["fc"]}
    result = score(bad)
    assert result["status"] == "reproduced" and result["lhd_runs"] == 5 and result["cause"] == "diverged"


def test_accuracy_baseline_needs_three_epochs_in_a_row():
    low = np.array([0.5] * 6)
    rows = [{"epoch": i + 1, "val_accuracy": v} for i, v in enumerate([0.4, 0.4, 0.6, 0.4, 0.4, 0.4])]
    assert accuracy_epoch(rows, low) == 6 and accuracy_epoch(rows[:5], low) is None


def test_table_has_counts_and_shares():
    one = {"detected_bugs": 1, "detected_runs": 6, "false_positives": 1, "median_epoch": 3.0}
    table = markdown({"bugs": 2, "faulty_runs": 10, "healthy_runs": 10, "lhd": one, "four_signal": one, "accuracy": one,
                      "not_reproduced": {"bugs": 4, "lhd": 2, "four_signal": 1, "accuracy": 0}, "first_search": {"bugs": 0},
                      "kinds": {"loss": {"bugs": 2, "lhd": 2, "four_signal": 1, "accuracy": 0}}, "libraries": {}})
    assert "| Programs detected although the score was not lower | 2 of 4 (50%) | 1 of 4 (25%) | 0 of 4 (0%) |" in table
    assert "| Loss | 2 | 2 | 1 | 0 |" in table and "first search" not in table
    assert "| Bugs detected | 1 of 2 (50%) |" in table and "| Median detection epoch | 3 |" in table


def test_compare_counts_every_bug_once():
    row = lambda lhd, accuracy, first=3.0, second=3.0: {"lhd_runs": lhd, "accuracy_runs": accuracy, "lhd_epoch": first, "accuracy_epoch": second}
    found = compare([row(5, 5, 3, 6), row(3, 4), row(5, 3, 7, 4), row(5, 2), row(0, 5), row(2, 2)])
    assert found == {"both": 3, "only_lhd": 1, "only_accuracy": 1, "neither": 1, "lhd_earlier": 1, "same_epoch": 1, "lhd_later": 1}


def test_the_whole_script_with_three_programs(tmp_path, monkeypatch, capsys):
    (tmp_path / "bugs").mkdir(), (tmp_path / "runs").mkdir(), (tmp_path / "data").mkdir()
    (tmp_path / "data" / "posts.csv").write_text("order,question,url,removed\n1,11,u,\n2,33,u,\n")
    for name, bug in (("so_11", {"change": 0.0, "top": 0.5}), ("ds_22", {"top": 0.4}), ("so_33", {})):
        (tmp_path / "bugs" / f"{name}.py").write_text(f'"""Title {name}\n\nlibrary  Keras\nkind     last activation\n"""\n')
        with gzip.open(tmp_path / "runs" / f"{name}.json.gz", "wt") as f:
            json.dump(runs(bug), f)
    monkeypatch.setattr(sys, "argv", ["score", *(f"--{n}={tmp_path / n}" for n in ("runs", "bugs", "data", "out"))])
    module.main()
    summary = json.loads((tmp_path / "out" / "summary.json").read_text())
    assert summary["programs"] == 3 and summary["status"] == {"not reproduced": 1, "reproduced": 2}
    assert summary["lhd"]["detected_bugs"] == 1 and summary["accuracy"]["detected_bugs"] == 2
    assert summary["first_search"] == {"bugs": 1, "lhd": 1, "four_signal": 1, "accuracy": 1}
    assert summary["same_steps"]["bugs"] == summary["seeds_differ"]["bugs"] == 2 and summary["not_reproduced"]["bugs"] == 1
    assert [r["title"] for r in csv.DictReader(open(tmp_path / "out" / "bugs.csv"))] == ["Title ds_22", "Title so_11", "Title so_33"]
    assert summary["kinds"] == {"last activation": {"bugs": 2, "lhd": 1, "four_signal": 1, "accuracy": 2}}
    assert summary["libraries"] == {"Keras": {"bugs": 2, "lhd": 1, "four_signal": 1, "accuracy": 2}}
    assert "2 reproduced bugs" in (tmp_path / "out" / "table.md").read_text()


def test_library_is_the_one_of_the_post():
    names = ("Keras, TensorFlow 2", "TensorFlow.js, rebuilt in Keras", "PyTorch", "TFLearn, rebuilt in PyTorch")
    assert [library({"library": n}) for n in names] == ["Keras", "TensorFlow", "PyTorch", "Other"]
