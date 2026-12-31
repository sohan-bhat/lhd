"""What every bug program imports: the run that LHD records, the data, and the scores."""

from __future__ import annotations

import os

os.environ["KERAS_BACKEND"] = "torch"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import math
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

torch.backends.mps.is_available = lambda: False  # LHD reads the weights on the CPU, also on a Mac

import keras
from keras import Input, Model, Sequential, layers

from lhd.recorder import Recorder
from realbugs.adapter import AutoAdapter, call
from realbugs.losses import softmax_loss
from realbugs.store import arrays

PROBE = 256


class Run:
    """One training run of a bug program, with LHD's signals and a score for every epoch.

    The score is higher for a better network, such as the validation accuracy, or minus the
    validation error of a regression, and is measured the same way with and without the bug.
    """

    def __init__(self, seed: int):
        self.seed = seed
        self.recorder = None
        self.score = None
        self.steps = []  # the training steps of every epoch
        self.start = time.perf_counter()
        keras.utils.set_random_seed(seed)
        torch.manual_seed(seed)

    def watch(self, model, probe, score, layers: dict | None = None) -> None:
        """Start to record a network. Call once, before the first epoch.

        probe holds inputs exactly as the network receives them, or a tuple for several inputs.
        score is a function with no arguments. layers is needed only for layers that the
        network object does not contain.
        """
        cut = tuple(_tensor(x)[:PROBE] for x in probe) if isinstance(probe, tuple) else _tensor(probe)[:PROBE]
        self.adapter = AutoAdapter(model, layers)
        self.model = model
        self.recorder = Recorder(self.adapter, cut)
        self.score = score

    def epochs(self, count: int):
        """Loop over the epochs of a PyTorch program."""
        for epoch in range(1, count + 1):
            self._begin()
            yield epoch
            self._end()

    def batch(self) -> None:
        """Record the gradients. Call after the backward pass and before the optimizer step."""
        self.steps[-1] += 1
        self.recorder.after_batch()

    def fit(self, model, *data, probe, score, layers: dict | None = None, **options):
        """model.fit of Keras with LHD recording, and every option of model.fit is allowed."""
        self.watch(model, probe, score, layers)
        extra = options.pop("callbacks", [])
        return model.fit(*data, verbose=0, callbacks=[*extra, _Epochs(self)], **options)

    def batches(self) -> keras.callbacks.Callback:
        """A Keras callback that records only the gradients, for a program that calls fit in a loop."""
        return _Batches(self)

    def _begin(self) -> None:
        self.steps.append(0)
        self.recorder.start_epoch()
        if not isinstance(self.model, keras.Model):
            self.model.train()

    def _end(self) -> None:
        training = self.model.training
        with torch.no_grad():
            value = float(self.score())
        if not isinstance(self.model, keras.Model):
            self.model.train(training)
        epoch = len(self.recorder.history) + 1
        self.recorder.end_epoch(epoch, None, value, time.perf_counter() - self.start)


class _Batches(keras.callbacks.Callback):
    def __init__(self, run: Run):
        super().__init__()
        self.run = run

    def on_train_batch_end(self, batch, logs=None):
        self.run.batch()


class _Epochs(_Batches):
    def on_epoch_begin(self, epoch, logs=None):
        self.run._begin()

    def on_epoch_end(self, epoch, logs=None):
        self.run._end()


def _tensor(x, label: bool = False) -> torch.Tensor:
    """A PyTorch tensor with float32 values, or int64 for word numbers and class numbers."""
    x = x.detach() if isinstance(x, torch.Tensor) else torch.as_tensor(np.array(x))
    if x.dtype == torch.bool or (x.dtype == torch.uint8 and not label):
        return x.float()
    return x.float() if x.is_floating_point() else x.long()


def output(model, x, size: int = 512) -> np.ndarray:
    """The output of the network for x in evaluation mode, where a tuple holds several inputs."""
    parts = tuple(_tensor(p) for p in x) if isinstance(x, tuple) else (_tensor(x),)
    found = []
    with torch.no_grad():
        for start in range(0, len(parts[0]), size):
            piece = tuple(p[start:start + size] for p in parts)
            result = call(model, piece if isinstance(x, tuple) else piece[0])
            found.append((result[0] if isinstance(result, (tuple, list)) else result).detach().numpy())
    return np.concatenate(found)


def accuracy(out, y) -> float:
    """Share of rows where the largest output is the right class. y holds class numbers or one-hot rows."""
    out, y = np.asarray(out), np.asarray(y)
    truth = y.argmax(-1) if y.ndim == out.ndim and y.shape[-1] > 1 else y.reshape(out.shape[:-1])
    if not np.isfinite(out).all():
        return 0.0
    return float((out.argmax(-1) == truth).mean())


def binary_accuracy(out, y, cut: float = 0.5) -> float:
    """Share of right answers for one output. The cut is 0.5 for a probability and 0 for a logit."""
    out, y = np.asarray(out).reshape(-1), np.asarray(y).reshape(-1)
    if not np.isfinite(out).all():
        return 0.0
    return float(((out > cut) == (y > 0.5)).mean())


def minus_error(out, y) -> float:
    """Minus the mean squared error, so a higher score is better."""
    out, y = np.asarray(out, dtype=np.float64), np.asarray(y, dtype=np.float64)
    value = -float(np.mean((out.reshape(y.shape) - y) ** 2))
    return value if math.isfinite(value) else -1e30


def minibatches(x, y, size: int, shuffle: bool = True):
    """Mini-batches of PyTorch tensors in a new order for each epoch."""
    x, y = _tensor(x), _tensor(y, label=True)
    order = torch.randperm(len(x)) if shuffle else torch.arange(len(x))
    for start in range(0, len(x), size):
        rows = order[start:start + size]
        yield x[rows], y[rows]


def images(name: str, train: int = 3000, test: int = 1000):
    """mnist, fashion_mnist, cifar10 or cifar100 with raw pixels from 0 to 255, as (x, y), (xv, yv)."""
    data = arrays(name)
    pick, pickv = _rows(len(data["y"]), train), _rows(len(data["yv"]), test)
    return tuple((np.array(data[a][rows]), np.array(data[b][rows])) for a, b, rows in (("x", "y", pick), ("xv", "yv", pickv)))


def reviews(words: int = 5000, length: int = 100, train: int = 2000, test: int = 1000, name: str = "imdb"):
    """IMDB reviews with a 0 or 1 label, or reuters news with 46 topics, as padded word numbers, as (x, y), (xv, yv)."""
    data = arrays(name)
    found = []
    for a, b, count in (("x", "y", train), ("xv", "yv", test)):
        pick, start = _rows(len(data[b]), count), data[f"{a}_start"]
        rows = [np.array(data[a][start[i]:start[i + 1]]) for i in pick]
        rows = [np.where(r < words, r, 2) for r in rows]
        found.append((keras.utils.pad_sequences(rows, length), np.array(data[b][pick])))
    return tuple(found)


def table(name: str, test: float = 0.25):
    """iris, digits, wine, breast_cancer or diabetes from scikit-learn, as (x, y), (xv, yv)."""
    from sklearn import datasets
    x, y = getattr(datasets, f"load_{name}")(return_X_y=True)
    return split(x, y, test)


def classes(rows: int, features: int, count: int = 2, spread: float = 1.0, seed: int = 0, scale=1.0, shift=0.0, test: float = 0.25):
    """Generated rows with one cluster per class. scale and shift, one number or one per feature, set the units."""
    rng = np.random.default_rng(seed)
    centers = rng.normal(size=(count, features)) * 1.5
    y = rng.integers(0, count, rows)
    x = centers[y] + rng.normal(size=(rows, features)) * spread
    return split(x * np.asarray(scale) + np.asarray(shift), y, test)


def numbers(rows: int, features: int, noise: float = 0.05, seed: int = 0, scale=1.0, shift=0.0, test: float = 0.25):
    """Generated rows with a smooth target of about -1 to 1 for a regression."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(-1, 1, size=(rows, features))
    w, v = rng.normal(size=features), rng.normal(size=features)
    y = np.tanh(x @ w / np.sqrt(features) * 1.5 + np.sin(x @ v)) + rng.normal(size=rows) * noise
    return split(x * np.asarray(scale) + np.asarray(shift), y, test)


def series(steps: int = 1200, noise: float = 0.05, seed: int = 0) -> np.ndarray:
    """One generated time series of about -1 to 1, with two cycles and noise."""
    t = np.arange(steps)
    wave = 0.6 * np.sin(t * 2 * np.pi / 25) + 0.4 * np.sin(t * 2 * np.pi / 60)
    return (wave + np.random.default_rng(seed).normal(size=steps) * noise).astype(np.float32)


def windows(values: np.ndarray, length: int, ahead: int = 1, test: float = 0.25):
    """Windows of a time series and the value that follows each window, as (x, y), (xv, yv)."""
    values = np.asarray(values)
    x = np.stack([values[i:i + length] for i in range(len(values) - length - ahead + 1)])
    y = np.stack([values[i + length + ahead - 1] for i in range(len(x))])
    cut = int(len(x) * (1 - test))
    return (x[:cut], y[:cut]), (x[cut:], y[cut:])


def split(x, y, test: float = 0.25):
    """The same shuffled split for every run, as (x, y), (xv, yv) with float32 inputs."""
    order = np.random.default_rng(12345).permutation(len(x))
    cut = int(len(x) * (1 - test))
    x = np.asarray(x)
    x = x.astype(np.float32) if x.dtype == np.float64 else x
    y = np.asarray(y)
    y = y.astype(np.float32) if y.dtype == np.float64 else y
    return (x[order[:cut]], y[order[:cut]]), (x[order[cut:]], y[order[cut:]])


def _rows(total: int, count: int) -> np.ndarray:
    return np.sort(np.random.default_rng(12345).permutation(total)[:count])


def one_hot(y, count: int) -> np.ndarray:
    """One-hot rows of class numbers."""
    return np.eye(count, dtype=np.float32)[np.asarray(y).reshape(-1).astype(int)]
