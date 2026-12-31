"""Writes the decision for every screened post and the credit for every rebuilt post."""

import csv
import gzip
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from realbugs.choose import SITES

LICENSE = "CC BY-SA 4.0"
HOSTS = {"so": "stackoverflow.com", **{short: host for short, host in SITES.values()}}


def rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in gzip.open(path, "rt")] if path.exists() else []


def posts(raw: Path) -> dict[str, tuple[dict, dict]]:
    """The question and the answer behind every program name, such as so_48187607."""
    questions, answers = {}, {}
    for name in ("phrase", "title"):
        for q in rows(raw / f"questions_{name}.jsonl.gz"):
            questions.setdefault(f"so_{q['id']}", q)
        for a in rows(raw / f"answers_{name}.jsonl.gz"):
            answers.setdefault(f"so_{a['question']}", a)
    for name, (short, _) in SITES.items():
        for q in rows(raw / f"more_questions_{name}.jsonl.gz"):
            questions.setdefault(f"{short}_{q['id']}", q)
        for a in rows(raw / f"more_answers_{name}.jsonl.gz"):
            answers.setdefault(f"{short}_{a['question']}", a)
    return {name: (q, answers[name]) for name, q in questions.items() if name in answers}


def main(raw: Path, out: Path) -> None:
    found = posts(raw)
    decisions = [row for path in sorted((raw / "screen").glob("*.csv")) for row in csv.DictReader(open(path))]
    for row in decisions:
        row["post"] = row["question"] if "_" in row["question"] else f"so_{row['question']}"
    with open(out / "decisions.csv", "w", newline="") as f:
        table = csv.DictWriter(f, ["post", "decision", "reason"], extrasaction="ignore")
        table.writeheader()
        table.writerows(decisions)
    kept = sorted(row["post"] for row in decisions if row["decision"] == "kept")
    with open(out / "credits.csv", "w", newline="") as f:
        table = csv.writer(f)
        table.writerow(["program", "asked", "question", "question_author", "answer", "answer_author", "post_license", "program_license"])
        for name in kept:
            q, a = found[name]
            host = HOSTS[name.split("_")[0]]
            asked = datetime.fromtimestamp(q["created"], timezone.utc).date()
            table.writerow([name, asked, f"https://{host}/q/{q['id']}", q["author"], f"https://{host}/a/{a['id']}", a["author"],
                            q["license"], LICENSE])
    print(len(decisions), "decisions,", len(kept), "credits")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
