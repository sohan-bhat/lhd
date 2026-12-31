"""The third search, in the public dumps of three other Stack Exchange sites up to April 2024.

Every question that passes the filter of the second search counts, also without a word of the first search.
"""

import gzip
import json
import re
import sys
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path

from realbugs.choose import SETUP, plain, verdict


def rows(path: Path):
    """The attributes of every row of one XML file of a dump."""
    steps = ET.iterparse(path, events=("start", "end"))
    _, root = next(steps)
    for step, row in steps:
        if step == "end" and row.tag == "row":
            yield dict(row.attrib)
            root.clear()


def questions(path: Path, site: str) -> dict:
    """The questions about bad training of a network, by number."""
    found = {}
    for r in rows(path):
        if r["PostTypeId"] != "1":
            continue
        created = datetime.fromisoformat(r["CreationDate"]).replace(tzinfo=timezone.utc)
        q = {"site": site, "id": int(r["Id"]), "answer": int(r.get("AcceptedAnswerId", 0)), "title": r["Title"],
             "tags": re.findall(r"[^<>|]+", r.get("Tags", "")), "score": int(r["Score"]), "created": int(created.timestamp()),
             "license": r["ContentLicense"], "owner": r.get("OwnerUserId"), "text": plain(r["Body"])}
        if not verdict({**q, "answer_text": "x" * 40}, SETUP):
            found[q["id"]] = q
    return found


def answers(path: Path, asked: dict) -> list[dict]:
    """The accepted answer of every question, and the other answers with at least one vote."""
    return [{"id": int(r["Id"]), "question": int(r["ParentId"]), "score": int(r["Score"]), "owner": r.get("OwnerUserId"),
             "license": r["ContentLicense"], "text": plain(r["Body"])} for r in rows(path)
            if r["PostTypeId"] == "2" and int(r["ParentId"]) in asked
            and (int(r["Id"]) == asked[int(r["ParentId"])]["answer"] or int(r["Score"]) >= 1)]


def main(site: str, dump: Path, out: Path) -> None:
    asked = questions(dump / "Posts.xml", site)
    found = {"questions": list(asked.values()), "answers": answers(dump / "Posts.xml", asked)}
    owners = {post["owner"] for posts in found.values() for post in posts}
    names = {r["Id"]: r["DisplayName"] for r in rows(dump / "Users.xml") if r["Id"] in owners}
    for kind, posts in found.items():
        with gzip.open(out / f"{kind}_{site}.jsonl.gz", "wt") as f:
            for post in posts:
                f.write(json.dumps({**post, "author": names.get(post["owner"])}) + "\n")
        print(site, len(posts), kind)


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]))
