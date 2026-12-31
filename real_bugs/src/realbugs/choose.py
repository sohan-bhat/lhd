"""Filters the collected posts by a fixed rule and puts the posts in one random order."""

import csv
import gzip
import html
import json
import random
import re
import sys
from pathlib import Path

SEED = 20261230
MODEL = re.compile(r"Dense\(|Linear\(|Conv[123]D?d?\(|LSTM|GRU|SimpleRNN|nn\.Module|Sequential|tf\.Variable|tf\.layers|"
                   r"tf\.matmul|fully_connected|Embedding\(")
TRAINS = re.compile(r"\.fit\(|fit_generator|\.backward\(|\.minimize\(|train_on_batch|apply_gradients|GradientTape|\.step\(")
SETUP = re.compile(r"\.compile\(|optimizer|optim\.|loss", re.I)
CRASH = re.compile(r"Traceback \(most recent|\b\w*(?:Error|Exception): ")
CRASH_TITLE = re.compile(r"error\b(?! rate)|exception|traceback|cuda|gpu|install|version|import", re.I)
SYMPTOM = re.compile(
    r"(?:not|n't|never|no|without|stops?|barely|hardly|fails? to|unable to)\W+(?:\w+\W+){0,4}?(?:learn|improv|decreas|increas|converg|"
    r"chang|train|updat|reduc|better|good|work|drop|mov)|stuck|constant|plateau|stagnat|same (?:output|prediction|class|value|result|number|loss|"
    r"accuracy|label)|always (?:predict|output|return|giv|zero|the same|0|1)|\bnan\b|\binf\b|(?:low|bad|poor|terrible|horrible|weird|strange|wrong|"
    r"random|zero|0|100)%? (?:accuracy|results?|predictions?|performance|loss|outputs?)|explod|vanish|diverg|dying|dead (?:relu|neuron)|"
    r"guess(?:es|ing)?", re.I)


def load(folder: Path) -> list[dict]:
    """Every question of the first search together with the accepted answer."""
    found, answers = {}, {}
    for name in ("phrase", "title"):
        for line in gzip.open(folder / f"questions_{name}.jsonl.gz", "rt"):
            row = json.loads(line)
            first = found.setdefault(row["id"], row)
            first["matched"] = sorted({*first["matched"], *row["matched"]})
        for line in gzip.open(folder / f"answers_{name}.jsonl.gz", "rt"):
            row = json.loads(line)
            answers[row["question"]] = row
    return [{**q, "text": plain(q["body"]), "answer_text": plain(answers[i]["body"]), "answer_author": answers[i]["author"]}
            for i, q in sorted(found.items()) if i in answers]


def load_dump(folder: Path, seen: set) -> list[dict]:
    """The questions of the second search with the accepted answer, or else with the highest answer that has a vote."""
    answers = {}
    for path in sorted(folder.rglob("answers_*.jsonl.gz")):
        for a in map(json.loads, gzip.open(path, "rt")):
            answers.setdefault(a["question"], []).append(a)
    posts = []
    for path in sorted(folder.rglob("questions_*.jsonl.gz")):
        for q in map(json.loads, gzip.open(path, "rt")):
            options = answers.get(q["id"])
            if q["id"] in seen or not options:
                continue
            best = max(options, key=lambda a: (a["id"] == q["answer"], a["score"], -a["id"]))
            posts.append({**q, "answer_text": best["text"], "answer_owner": best["owner"], "answer": best["id"]})
    return posts


def plain(body: str) -> str:
    """The text of a post, with code blocks kept between fences."""
    body = re.sub(r"<pre[^>]*><code[^>]*>(.*?)</code></pre>", lambda m: "\n```\n" + m.group(1) + "\n```\n", body, flags=re.S)
    return re.sub(r"\n{3,}", "\n\n", html.unescape(re.sub(r"<[^>]+>", "", body))).strip()


def verdict(post: dict, trains: re.Pattern = TRAINS) -> str:
    """The first rule that removes the post, or an empty string for a post that stays."""
    text = post["text"]
    parts = text.split("```")
    code, words = "\n".join(parts[1::2]), post["title"] + "\n" + "\n".join(parts[0::2])
    if not MODEL.search(code):
        return "no network code"
    if not trains.search(code):
        return "no training code"
    if CRASH.search(text) or CRASH_TITLE.search(html.unescape(post["title"])):
        return "crash or setup problem"
    if not SYMPTOM.search(words):
        return "no sign of bad training"
    if len(text) > 12000:
        return "longer than 12,000 characters"
    if len(post["answer_text"]) < 40:
        return "answer shorter than 40 characters"
    return ""


def main(folder: Path, out: Path, second: bool) -> None:
    first = load(folder)
    if second:
        # Posts of the first search with a loss or an optimizer but no training call join the second search
        posts = load_dump(folder / "dump", {p["id"] for p in first}) + [p for p in first if verdict(p) == "no training code"]
    else:
        posts = first
    reasons = {p["id"]: verdict(p, SETUP if second else TRAINS) for p in posts}
    kept = [p for p in posts if not reasons[p["id"]]]
    random.Random(SEED).shuffle(kept)
    out.mkdir(parents=True, exist_ok=True)
    url = "https://stackoverflow.com/questions/{}".format
    with open(out / ("posts_2.csv" if second else "posts.csv"), "w", newline="") as f:
        table = csv.writer(f)
        table.writerow(["order", "question", "url", "removed"])
        for n, p in enumerate(kept, 1):
            table.writerow([n, p["id"], url(p["id"]), ""])
        for p in posts:
            if reasons[p["id"]]:
                table.writerow(["", p["id"], url(p["id"]), reasons[p["id"]]])
    counts = {}
    for reason in reasons.values():
        counts[reason or "kept"] = counts.get(reason or "kept", 0) + 1
    print(len(posts), "posts", counts)
    batches = folder / "batches"
    batches.mkdir(exist_ok=True)
    size = 40
    for start in range(0, len(kept), size):
        lines = []
        for n, p in enumerate(kept[start:start + size], start + 1):
            lines.append(f"{'#' * 20} POST {n} | id so_{p['id']} | tags {', '.join(p['tags'])}\nTITLE {html.unescape(p['title'])}\n\n"
                         f"{p['text']}\n\n{'-' * 10} {'ANSWER' if second else 'ACCEPTED ANSWER'}\n{p['answer_text'][:5000]}\n")
        (batches / f"{'second' if second else 'batch'}_{start // size + 1:03d}.txt").write_text("\n".join(lines))
    print(len(kept), "posts in", (len(kept) + size - 1) // size, "batches")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), "second" in sys.argv[3:])
