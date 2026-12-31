"""The cross-entropy losses of Keras as in the version of the post.

The version decides what a wrong last activation does to the training.

cut     Keras up to 2.2 and TensorFlow up to 1.13. The loss gets the output, cut to the range from
        0.0000001 to 0.9999999, so an output of exactly 0 or 1 gives no gradient.
match   Keras 2.3 and TensorFlow 1.14 to 2.3. The loss gets the values before the activation when a
        softmax meets a categorical loss or a sigmoid meets the binary loss, and else the cut output.
always  TensorFlow 2.4 and later. The loss gets the values before every softmax and every sigmoid.
"""

from __future__ import annotations

import re

import torch
import torch.nn.functional as F
from keras.src.backend.torch import nn as backend

CUT = 1e-7
MATCH_FROM, ALWAYS_FROM = "2019-10-01", "2021-01-01"
mode = "always"


def of(library: str, asked: str) -> str:
    """The behavior for a post, from the version that the post shows, or else from the date of the question."""
    found = re.search(r"(TensorFlow|Keras) (\d+)\.(\d+)", library)
    if found:
        number = int(found[2]), int(found[3])
        if number >= (2, 4):
            return "always"
        return "cut" if number < ((1, 14) if found[1] == "TensorFlow" else (2, 3)) else "match"
    return "cut" if asked < MATCH_FROM else "match" if asked < ALWAYS_FROM else "always"


def use(name: str) -> None:
    """Choose the behavior for all losses of this process."""
    global mode
    mode = name


def _logits(output: torch.Tensor, activation: str, from_logits: bool) -> torch.Tensor | None:
    """The values before the last activation, when the version gives these values to the loss."""
    logits = getattr(output, "_keras_logits", None)
    if mode == "always" and logits is not None:
        return logits
    if from_logits:
        return output
    if logits is None or mode == "cut":
        return None
    again = torch.softmax(logits, -1) if activation == "softmax" else torch.sigmoid(logits)
    return logits if torch.equal(again, output) else None


def _cut(output: torch.Tensor) -> torch.Tensor:
    return output.clamp(CUT, 1 - CUT)


def softmax_loss(logits: torch.Tensor, labels: torch.Tensor, axis: int = -1) -> torch.Tensor:
    """tf.nn.softmax_cross_entropy_with_logits, one value per row.

    The gradient is the softmax minus the label, also for labels that do not add up to 1.
    """
    slope = ((torch.softmax(logits, axis) - labels).detach() * logits).sum(axis)
    return -(labels * torch.log_softmax(logits, axis)).sum(axis).detach() + slope - slope.detach()


def categorical_crossentropy(target, output, from_logits=False, axis=-1):
    if target.shape != output.shape:
        raise ValueError(f"The labels have the shape {tuple(target.shape)} and the outputs {tuple(output.shape)}.")
    logits = _logits(output, "softmax", from_logits)
    if logits is None:
        return -(target * _cut(output / output.sum(axis, keepdim=True)).log()).sum(axis)
    return softmax_loss(logits, target, axis)


def sparse_categorical_crossentropy(target, output, from_logits=False, axis=-1):
    if target.dim() == output.dim() and target.shape[-1] == 1:
        target = target.squeeze(-1)
    logits = _logits(output, "softmax", from_logits)
    values = _cut(output).log() if logits is None else logits
    return F.cross_entropy(values.movedim(axis, 1), target.long(), reduction="none")


def binary_crossentropy(target, output, from_logits=False):
    if target.shape != output.shape:
        raise ValueError(f"The labels have the shape {tuple(target.shape)} and the outputs {tuple(output.shape)}.")
    logits = _logits(output, "sigmoid", from_logits)
    if logits is not None:
        return F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    more = 0 if mode == "cut" else CUT
    output = _cut(output)
    return -(target * (output + more).log() + (1 - target) * (1 - output + more).log())


backend.categorical_crossentropy = categorical_crossentropy
backend.sparse_categorical_crossentropy = sparse_categorical_crossentropy
backend.binary_crossentropy = binary_crossentropy
