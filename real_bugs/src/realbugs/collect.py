"""The first search, for solved Stack Overflow questions about bad training, with the accepted answers.

phrase or title  one part of the search
names            the names of the authors of the posts in data/credits.csv
"""

import csv
import gzip
import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

API = "https://api.stackexchange.com/2.3"
TAGS = ("keras", "pytorch", "tensorflow", "neural-network")
MAX_PAGES = 4
RESERVE = 45
PHRASES = (
    "not learning", "loss not decreasing", "loss does not decrease", "accuracy not improving",
    "accuracy not increasing", "accuracy stuck", "loss stuck", "same output", "always predicts",
    "same prediction", "not converging", "does not converge", "loss nan", "constant loss",
    "constant accuracy", "low accuracy", "weights not updating", "gradients zero", "not training",
    "accuracy does not change", "random guessing", "loss increasing", "bad accuracy", "zero accuracy",
    "wrong predictions", "same class", "dying relu", "validation accuracy not", "poor results", "zero_grad",
)
TITLE_WORDS = ("accuracy", "loss", "learn", "converge", "nan", "predict", "gradient", "train", "weights")


def get(path: str, **params) -> dict:
    """One API call, with the pause that the API requests."""
    query = urllib.parse.urlencode({"site": "stackoverflow", "filter": "withbody", "pagesize": 100, **params})
    request = urllib.request.Request(f"{API}/{path}?{query}", headers={"Accept-Encoding": "gzip"})
    with urllib.request.urlopen(request, timeout=40) as response:
        body = response.read()
    if body[:2] == b"\x1f\x8b":
        body = gzip.decompress(body)
    data = json.loads(body)
    time.sleep(data.get("backoff", 0) + 0.15)
    return data


def save(path: Path, rows: dict) -> None:
    """Write rows sorted by id to a compressed file."""
    with gzip.open(path, "wt") as f:
        for key in sorted(rows):
            f.write(json.dumps(rows[key]) + "\n")


def add(found: dict, items: list, label: str) -> None:
    """Merge one page of questions into the collection."""
    for q in items:
        row = found.setdefault(q["question_id"], {
            "id": q["question_id"], "answer": q.get("accepted_answer_id"), "title": q["title"],
            "tags": q["tags"], "score": q["score"], "created": q["creation_date"],
            "license": q.get("content_license"), "author": q.get("owner", {}).get("display_name"),
            "body": q["body"], "matched": []})
        row["matched"].append(label)


def questions(folder: Path, by_title: bool) -> dict:
    """Every accepted-answer question found by phrase, or by a word in the title."""
    found, log, left = {}, [], None
    for word in TITLE_WORDS if by_title else PHRASES:
        for tag in TAGS:
            page, total, more = 1, 0, True
            while more and page <= (MAX_PAGES if by_title else 1):
                text = {"title": word} if by_title else {"q": f'"{word}"'}
                data = get("search/advanced", accepted="True", tagged=tag, sort="votes", order="desc", page=page, **text)
                add(found, data.get("items", []), f"{tag}/{'title ' if by_title else ''}{word}")
                total, more, page = total + len(data.get("items", [])), data.get("has_more", False), page + 1
                left = data.get("quota_remaining", 0)
                if left < RESERVE:
                    break
            log.append({"tag": tag, "text": word, "in": "title" if by_title else "post", "results": total, "more": more})
            if left < RESERVE:
                print("The daily API quota is almost used up after", word, tag)
                break
        if left < RESERVE:
            break
    name = "title" if by_title else "phrase"
    save(folder / f"questions_{name}.jsonl.gz", found)
    (folder / f"searches_{name}.json").write_text(json.dumps(log, indent=1))
    print(len(found), "questions from", len(log), "searches,", sum(1 for x in log if x["more"]), "not read to the end, quota left", left)
    return found


def answers(folder: Path, found: dict, name: str) -> None:
    """The accepted answer of every question."""
    ids = sorted({q["answer"] for q in found.values() if q["answer"]})
    rows = {}
    for start in range(0, len(ids), 100):
        data = get("answers/" + ";".join(map(str, ids[start:start + 100])))
        for a in data.get("items", []):
            rows[a["answer_id"]] = {"id": a["answer_id"], "question": a["question_id"], "score": a["score"],
                                    "author": a.get("owner", {}).get("display_name"),
                                    "license": a.get("content_license"), "body": a["body"]}
    save(folder / f"answers_{name}.jsonl.gz", rows)
    print(len(rows), "accepted answers, quota left", data.get("quota_remaining"))


def names(folder: Path) -> None:
    """The names of the authors that data/credits.csv gives only as a user number."""
    path = folder / "names.json"
    known = json.loads(path.read_text()) if path.exists() else {}
    wanted = {row[key].rsplit("/", 1)[1] for row in csv.DictReader(open("data/credits.csv")) for key in ("question_author", "answer_author")
              if row[key].startswith("https://stackoverflow.com/users/")}
    ids = sorted(wanted - set(known), key=int)
    for start in range(0, len(ids), 100):
        data = get("users/" + ";".join(ids[start:start + 100]))
        known.update({str(u["user_id"]): u["display_name"] for u in data["items"]})
    path.write_text(json.dumps(known, indent=1, sort_keys=True))
    print(len(known), "names")


if __name__ == "__main__":
    out, kind = Path(sys.argv[1]), sys.argv[2]
    out.mkdir(parents=True, exist_ok=True)
    if kind == "names":
        names(out)
    else:
        answers(out, questions(out, kind == "title"), kind)
