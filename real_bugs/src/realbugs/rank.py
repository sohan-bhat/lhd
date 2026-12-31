"""Puts the third search and the unread rest of the second search in one order, the most promising posts first.

A word model learns from the posts read so far which posts are kept. The model gets the text of the posts and the decisions,
and no score and no report.
"""

import collections
import csv
import math
import re
import sys
from pathlib import Path

import numpy as np

from realbugs.choose import SETUP, SITES, SIZE, link, load_dump, name, select, verdict, write_batches

READ = 6  # batches of the second search that were given out in the random order
LEARNED = (1, 3, 5)  # batches of the second search that were finished when the order was made
STRENGTH = 3


def words(post: dict) -> collections.Counter:
    """Single words and pairs of words from the title, the question and the answer, and single words from the code."""
    parts = post["text"].split("```")
    found = collections.Counter()
    for place, text in (("title", post["title"]), ("question", " ".join(parts[0::2])), ("answer", post["answer_text"][:5000]),
                        ("code", " ".join(parts[1::2]))):
        w = re.findall(r"[a-z_][a-z_0-9]+|\d+(?:\.\d+)?", text.lower())
        found.update((place, x) for x in w)
        if place != "code":
            found.update((place, *pair) for pair in zip(w, w[1:]))
    return found


def table(posts: list[collections.Counter], weight: dict) -> np.ndarray:
    """One row of unit length for each post, where rare words weigh more."""
    column = {w: k for k, w in enumerate(weight)}
    x = np.zeros((len(posts), len(column)), np.float32)
    for row, found in zip(x, posts):
        for w, count in found.items():
            if w in column:
                row[column[w]] = (1 + math.log(count)) * weight[w]
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)


def chances(read: list[dict], kept: list[bool], waiting: list[dict]) -> np.ndarray:
    """The chance of each waiting post to be kept, from a logistic regression on the words of the posts read before."""
    read, waiting = [words(p) for p in read], [words(p) for p in waiting]
    seen = collections.Counter(w for found in read for w in found)
    weight = {w: math.log(len(read) / n) + 1 for w, n in seen.items() if n >= 3}
    x, y = table(read, weight), np.array(kept, float)
    kernel, a = x @ x.T + 1, np.zeros(len(y))
    for _ in range(30):
        f = kernel @ a
        p = 1 / (1 + np.exp(-f))
        spread = np.maximum(p * (1 - p), 1e-6)
        a = np.linalg.solve(kernel + np.diag(1 / (STRENGTH * spread)), f + (y - p) / spread)
    out = [(table(waiting[i:i + 200], weight) @ x.T + 1) @ a for i in range(0, len(waiting), 200)]
    return 1 / (1 + np.exp(-np.concatenate(out)))


def main(folder: Path, out: Path) -> None:
    first, second = select(folder, False)[0], select(folder, True)[0]
    decisions = {row["post"]: row["decision"] for row in csv.DictReader(open(out / "decisions.csv"))}
    read = first + [p for batch in LEARNED for p in second[(batch - 1) * SIZE:batch * SIZE]]
    waiting = second[READ * SIZE:]
    titles, removed = {p["title"].lower() for p in first + second}, []
    folders = [(folder / "dump_3", {p["id"] for p in first + second})] + [(folder / "sites" / site, set()) for site in list(SITES)[1:]]
    for source, seen in folders:
        for p in load_dump(source, seen):
            reason = verdict(p, SETUP) or ("same title as a post of an earlier search" if p["title"].lower() in titles else "")
            removed.append((p, reason)) if reason else waiting.append(p)
    chance = chances(read, [decisions[name(p)] == "kept" for p in read], waiting)
    order = sorted(range(len(waiting)), key=lambda i: (-chance[i], name(waiting[i])))
    with open(out / "posts_3.csv", "w", newline="") as f:
        rows = csv.writer(f)
        rows.writerow(["order", "question", "url", "chance", "removed"])
        rows.writerows([n, name(waiting[i]), link(waiting[i]), f"{chance[i]:.3f}", ""] for n, i in enumerate(order, 1))
        rows.writerows(["", name(p), link(p), "", reason] for p, reason in removed)
    print(collections.Counter(name(p)[:2] for p in waiting), "waiting,", collections.Counter(reason for _, reason in removed))
    write_batches(folder / "batches", [waiting[i] for i in order], "third", "ANSWER")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
