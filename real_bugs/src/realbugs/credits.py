"""Writes the decision for every screened post and the credit for every rebuilt post."""

import csv
import gzip
import json
import sys
from pathlib import Path

LICENSE = "CC BY-SA 4.0"


def main(raw: Path, bugs: Path, out: Path) -> None:
    posts, answers = {}, {}
    for path in sorted(raw.glob("questions_*.jsonl.gz")):
        for line in gzip.open(path, "rt"):
            row = json.loads(line)
            posts.setdefault(row["id"], row)
    for path in sorted(raw.glob("answers_*.jsonl.gz")):
        for line in gzip.open(path, "rt"):
            row = json.loads(line)
            answers[row["question"]] = row
    decisions = [row for path in sorted((raw / "screen").glob("*.csv")) for row in csv.DictReader(open(path))]
    with open(out / "decisions.csv", "w", newline="") as f:
        table = csv.DictWriter(f, ["question", "decision", "reason"], extrasaction="ignore")
        table.writeheader()
        table.writerows(decisions)
    with open(out / "credits.csv", "w", newline="") as f:
        table = csv.writer(f)
        table.writerow(["program", "question", "question_author", "answer", "answer_author", "post_license", "program_license"])
        for path in sorted(bugs.glob("so_*.py")):
            number = int(path.stem[3:])
            q, a = posts[number], answers[number]
            table.writerow([path.stem, f"https://stackoverflow.com/q/{number}", q["author"],
                            f"https://stackoverflow.com/a/{a['id']}", a["author"], q["license"], LICENSE])
    print(len(decisions), "decisions,", len(list(bugs.glob("so_*.py"))), "credits")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
