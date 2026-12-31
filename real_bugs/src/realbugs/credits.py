"""Writes the decision for every screened post and the credit for every rebuilt post."""

import csv
import gzip
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

LICENSE = "CC BY-SA 4.0"


def rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in gzip.open(path, "rt")] if path.exists() else []


def posts(raw: Path, wanted: set) -> dict[str, tuple[dict, list[dict]]]:
    """The question and the answers behind every wanted program name, such as so_48187607."""
    questions, answers = {}, {}
    for path in [raw / f"questions_{n}.jsonl.gz" for n in ("phrase", "title")] + sorted((raw / "dump").rglob("questions_*.jsonl.gz")):
        for q in rows(path):
            if f"so_{q['id']}" in wanted:
                questions.setdefault(f"so_{q['id']}", q)
    for path in [raw / f"answers_{n}.jsonl.gz" for n in ("phrase", "title")] + sorted((raw / "dump").rglob("answers_*.jsonl.gz")):
        for a in rows(path):
            if f"so_{a['question']}" in wanted:
                answers.setdefault(f"so_{a['question']}", []).append(a)
    return {name: (q, answers[name]) for name, q in questions.items()}


def author(post: dict, names: dict) -> str:
    """The name of the author, or the link to the author when the name is unknown."""
    if post.get("author"):
        return post["author"]
    user = post.get("owner")
    return names.get(str(user)) or (f"https://stackoverflow.com/users/{int(user)}" if user else "deleted user")


def main(raw: Path, out: Path) -> None:
    decisions = [row for path in sorted((raw / "screen").glob("*.csv")) for row in csv.DictReader(open(path))]
    for row in decisions:
        row["post"] = "so_" + row["question"].removeprefix("so_")
    with open(out / "decisions.csv", "w", newline="") as f:
        table = csv.DictWriter(f, ["post", "decision", "reason"], extrasaction="ignore")
        table.writeheader()
        table.writerows(decisions)
    kept = sorted(row["post"] for row in decisions if row["decision"] == "kept")
    found = posts(raw, set(kept))
    names = json.loads((raw / "names.json").read_text()) if (raw / "names.json").exists() else {}
    with open(out / "credits.csv", "w", newline="") as f:
        table = csv.writer(f)
        table.writerow(["program", "asked", "question", "question_author", "answer", "answer_author", "post_license", "program_license"])
        for name in kept:
            q, options = found[name]
            a = max(options, key=lambda a: (a["id"] == q["answer"], a["score"], -a["id"]))
            asked = datetime.fromtimestamp(q["created"], timezone.utc).date()
            table.writerow([name, asked, f"https://stackoverflow.com/q/{q['id']}", author(q, names), f"https://stackoverflow.com/a/{a['id']}",
                            author(a, names), q["license"], LICENSE])
    print(len(decisions), "decisions,", len(kept), "credits")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
