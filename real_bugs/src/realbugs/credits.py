"""Writes the decision for every screened post and the credit for every rebuilt post."""

import csv
import gzip
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from realbugs.choose import SITES, name

LICENSE = "CC BY-SA 4.0"


def rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in gzip.open(path, "rt")] if path.exists() else []


def posts(raw: Path, wanted: set) -> dict[str, tuple[dict, list[dict]]]:
    """The question and the answers behind every wanted program name, such as so_48187607."""
    questions, answers = {}, {}
    files = [(site, sorted((raw / "sites" / site).rglob("*.jsonl.gz"))) for site in list(SITES)[1:]]
    files.append(("so", [raw / f"{kind}_{n}.jsonl.gz" for n in ("phrase", "title") for kind in ("questions", "answers")]
                  + sorted((raw / "dump").rglob("*.jsonl.gz")) + sorted((raw / "dump_3").rglob("*.jsonl.gz"))))
    for site, paths in files:
        for path in paths:
            for post in rows(path):
                if "question" in post and f"{site}_{post['question']}" in wanted:
                    answers.setdefault(f"{site}_{post['question']}", []).append(post)
                elif "question" not in post and name(post) in wanted:
                    questions.setdefault(name(post), post)
    return {n: (q, answers[n]) for n, q in questions.items()}


def author(post: dict, site: str, names: dict) -> str:
    """The name of the author, or the link to the author when the name is unknown."""
    if post.get("author"):
        return post["author"]
    user = post.get("owner")
    return site.endswith("//stackoverflow.com") and names.get(str(user)) or (f"{site}/users/{int(user)}" if user else "deleted user")


def main(raw: Path, out: Path) -> None:
    decisions = [row for path in sorted((raw / "screen").glob("*.csv")) for row in csv.DictReader(open(path))]
    for row in decisions:
        row["post"] = row["question"] if "_" in row["question"] else "so_" + row["question"]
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
        for program in kept:
            q, options = found[program]
            site = f"https://{SITES[program[:2]]}"
            a = max(options, key=lambda a: (a["id"] == q["answer"], a["score"], -a["id"]))
            asked = datetime.fromtimestamp(q["created"], timezone.utc).date()
            table.writerow([program, asked, f"{site}/q/{q['id']}", author(q, site, names), f"{site}/a/{a['id']}", author(a, site, names),
                            q["license"], LICENSE])
    print(len(decisions), "decisions,", len(kept), "credits")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
