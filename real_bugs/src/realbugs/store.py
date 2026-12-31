"""Keeps the public datasets as plain arrays, so many runs can read one copy at the same time."""

from __future__ import annotations

import os
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np

FOLDER = Path(os.environ.get("REALBUGS_DATA", Path.home() / ".cache" / "realbugs"))
IMAGES = ("mnist", "fashion_mnist", "cifar10", "cifar100")
TEXTS = ("imdb", "reuters")


def arrays(name: str) -> dict[str, np.ndarray]:
    """The arrays x, y, xv and yv of a dataset, and for a text the start of every row."""
    folder = FOLDER / name
    if not folder.exists():
        _download(name, folder)
    return {path.stem: np.load(path, mmap_mode="r") for path in folder.glob("*.npy")}


def _download(name: str, folder: Path) -> None:
    import keras
    (x, y), (xv, yv) = getattr(keras.datasets, name).load_data()
    parts = {"y": np.asarray(y), "yv": np.asarray(yv)}
    if name in TEXTS:
        for key, rows in (("x", x), ("xv", xv)):
            parts[key] = np.concatenate([np.asarray(r, dtype=np.int32) for r in rows])
            parts[f"{key}_start"] = np.cumsum([0, *map(len, rows)])
    else:
        parts.update(x=x, xv=xv)
    FOLDER.mkdir(parents=True, exist_ok=True)
    made = Path(tempfile.mkdtemp(dir=FOLDER))
    for key, values in parts.items():
        np.save(made / f"{key}.npy", values)
    try:
        made.rename(folder)
    except OSError:  # Another run finished first
        shutil.rmtree(made)


if __name__ == "__main__":
    for dataset in (*IMAGES, *TEXTS):
        for attempt in range(5):
            try:
                print(dataset, {k: v.shape for k, v in arrays(dataset).items()})
                break
            except Exception as problem:
                print(dataset, "failed", problem)
                time.sleep(20)
        else:
            raise SystemExit(f"The dataset {dataset} could not be downloaded. Start the workflow again.")
