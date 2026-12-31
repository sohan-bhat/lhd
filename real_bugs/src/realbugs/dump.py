"""The second search, in the public dump of Stack Overflow up to June 2023.

questions  every question with a tag and a word of the first search, from one file of the dump
answers    the accepted answer of these questions, and the other answers with at least one vote
"""

import gzip
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

from realbugs.choose import SETUP, verdict
from realbugs.collect import PHRASES, TAGS, TITLE_WORDS

TITLE = re.compile(r"\b(?:" + "|".join(TITLE_WORDS) + ")", re.I)


def matches(title: str, body: str, tags: list[str]) -> bool:
    """Whether a question has a tag of the first search and a title word or a phrase of the first search."""
    if not set(tags) & set(TAGS):
        return False
    text = f"{title} {body}".lower()
    return bool(TITLE.search(title)) or any(phrase in text for phrase in PHRASES)


def rows(path: Path, kind: int):
    """The questions, kind 1, or the answers, kind 2, of one parquet file."""
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    names = ["Id", "PostTypeId", "AcceptedAnswerId", "ParentId", "Score", "Body", "Title", "ContentLicense", "CreationDate", "OwnerUserId", "Tags"]
    for batch in pq.ParquetFile(path).iter_batches(20000, columns=names):
        yield from batch.filter(pc.equal(batch["PostTypeId"], kind)).to_pylist()


def questions(path: Path) -> list[dict]:
    found = []
    for r in rows(path, 1):
        tags = r["Tags"] or []
        if matches(r["Title"] or "", r["Body"] or "", tags):
            created = datetime.fromisoformat(r["CreationDate"]).replace(tzinfo=timezone.utc)
            found.append({"id": r["Id"], "answer": r["AcceptedAnswerId"], "title": r["Title"], "tags": tags, "score": r["Score"],
                          "created": int(created.timestamp()), "license": r["ContentLicense"], "owner": r["OwnerUserId"], "text": r["Body"]})
    return found


def answers(path: Path, folder: Path) -> list[dict]:
    asked = {}
    for part in sorted(folder.rglob("questions_*.jsonl.gz")):
        for q in map(json.loads, gzip.open(part, "rt")):
            if not verdict({**q, "answer_text": "x" * 40}, SETUP):
                asked[q["id"]] = q["answer"]
    return [{"id": r["Id"], "question": r["ParentId"], "score": r["Score"], "owner": r["OwnerUserId"], "license": r["ContentLicense"],
             "text": r["Body"]} for r in rows(path, 2)
            if r["ParentId"] in asked and (r["Id"] == asked[r["ParentId"]] or r["Score"] >= 1)]


def main(kind: str, path: str, out: str, folder: str = "") -> None:
    found = questions(Path(path)) if kind == "questions" else answers(Path(path), Path(folder))
    with gzip.open(out, "wt") as f:
        for row in found:
            f.write(json.dumps(row) + "\n")
    print(Path(out).name, len(found), kind, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
