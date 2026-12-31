"""Parts of old Keras versions that Keras 3 changed, chosen by the version of the post like the losses.

gates   Keras up to 2.2 and TensorFlow 1 have a hard sigmoid in the gates of LSTM and GRU layers.
steps   Keras 2 and TensorFlow up to 2.10 add the epsilon of RMSprop after the square root and not
        before, and raise the momentum of Nadam 250 times more slowly.
epsilon Keras up to 2.1.2 has an epsilon of 1e-8 in every optimizer, and later versions have 1e-7.
bias    An LSTM of another library has one bias vector. PyTorch adds two, so the second one stays at 0
        in a program that is rebuilt in PyTorch. Only a GRU of new Keras has two as in PyTorch.

For every post with Keras, the gradient of a relu is multiplied by 0 or 1 as in TensorFlow. A NaN from
the loss then reaches the weights, and PyTorch would turn this NaN into 0.
"""

from __future__ import annotations

import functools
import re

import keras
import torch
from keras.src.backend.torch import nn as backend
from keras.src.backend.torch.optimizers.torch_nadam import Nadam
from keras.src.backend.torch.optimizers.torch_rmsprop import RMSprop
from torch import nn

GATES_FROM, STEPS_FROM, EPSILON_FROM = "2019-10-01", "2022-11-18", "2018-01-16"
old = {"gates": False, "steps": False, "epsilon": False, "bias": False}


def of(library: str, asked: str) -> dict:
    """Which old parts a post needs, from the version that the post shows, or else from the date of the question."""
    if "rebuilt in Keras" in library:  # the parts of plain TensorFlow
        return dict.fromkeys(old, False)
    bias = "rebuilt in PyTorch" in library
    found = re.search(r"(TensorFlow|Keras) (\d+)\.(\d+)(?:\.(\d+))?", library)
    if not found:
        return {"gates": asked < GATES_FROM, "steps": asked < STEPS_FROM,
                "epsilon": asked < EPSILON_FROM and "TensorFlow" not in library, "bias": bias}
    number = tuple(int(n or 0) for n in found.groups()[1:])
    if found[1] == "TensorFlow":
        return {"gates": number < (2, 0), "steps": number < (2, 11), "epsilon": False, "bias": bias}
    return {"gates": number < (2, 3), "steps": number < (3, 0), "epsilon": number < (2, 1, 3), "bias": bias}


def use(gates: bool = False, steps: bool = False, epsilon: bool = False, bias: bool = False) -> None:
    """Choose the parts for all networks and optimizers of this process."""
    old.update(gates=gates, steps=steps, epsilon=epsilon, bias=bias)


class _Relu(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x > 0)
        return torch.relu(x)

    @staticmethod
    def backward(ctx, gradient):
        return gradient * ctx.saved_tensors[0]


@keras.saving.register_keras_serializable("realbugs")
def hard_sigmoid(x: torch.Tensor) -> torch.Tensor:
    """The hard sigmoid of Keras 2, which is steeper than the one of Keras 3."""
    return (0.2 * x + 0.5).clamp(0, 1)


def _with_gates(start):
    @functools.wraps(start)
    def init(self, *args, **options):
        if old["gates"] and len(args) < 3:
            options.setdefault("recurrent_activation", hard_sigmoid)
        start(self, *args, **options)
    return init


def _with_one_bias(start):
    @functools.wraps(start)
    def init(self, *args, **options):
        start(self, *args, **options)
        if old["bias"] and (old["gates"] or not isinstance(self, nn.GRU)):
            for name, p in self.named_parameters():
                if "bias_hh" in name:
                    nn.init.zeros_(p).requires_grad_(False)
    return init


def _with_epsilon(start):
    @functools.wraps(start)
    def init(self, *args, **options):
        if old["epsilon"]:
            options.setdefault("epsilon", 1e-8)
        start(self, *args, **options)
    return init


def _with_steps(new, before):
    @functools.wraps(new)
    def update(self, grads, variables, learning_rate):
        (before if old["steps"] else new)(self, grads, variables, learning_rate)
    return update


def _values(store, optimizer, variables) -> list[torch.Tensor]:
    return [store[optimizer._get_variable_index(v)].value for v in variables]


def _rmsprop(self, grads, variables, learning_rate) -> None:
    if self.centered or self.momentum > 0:  # these two did not change
        return _new_rmsprop(self, grads, variables, learning_rate)
    squares = _values(self._velocities, self, variables)
    torch._foreach_mul_(squares, self.rho)
    torch._foreach_addcmul_(squares, grads, grads, value=1 - self.rho)
    below = torch._foreach_add(torch._foreach_sqrt(squares), self.epsilon)
    torch._foreach_addcdiv_([v.value for v in variables], grads, below, value=-float(learning_rate))


def _nadam(self, grads, variables, learning_rate) -> None:
    step = int(self.iterations) + 1
    now, after = [self.beta_1 * (1 - 0.5 * 0.96 ** (0.004 * s)) for s in (step, step + 1)]
    product = float(self._u_product) * now
    self._u_product.assign(product)
    means, squares = [_values(store, self, variables) for store in (self._momentums, self._velocities)]
    torch._foreach_mul_(means, self.beta_1)
    torch._foreach_add_(means, grads, alpha=1 - self.beta_1)
    torch._foreach_mul_(squares, self.beta_2)
    torch._foreach_addcmul_(squares, grads, grads, value=1 - self.beta_2)
    above = torch._foreach_mul(means, after / (1 - product * after))
    torch._foreach_add_(above, torch._foreach_mul(grads, (1 - now) / (1 - product)))
    below = torch._foreach_sqrt(torch._foreach_div(squares, 1 - self.beta_2 ** step))
    torch._foreach_add_(below, self.epsilon)
    torch._foreach_addcdiv_([v.value for v in variables], above, below, value=-float(learning_rate))


_new_rmsprop = RMSprop._parallel_update_step
RMSprop._parallel_update_step = _with_steps(_new_rmsprop, _rmsprop)
Nadam._parallel_update_step = _with_steps(Nadam._parallel_update_step, _nadam)
for layer in (keras.layers.LSTM, keras.layers.GRU):
    layer.__init__ = _with_gates(layer.__init__)
for name in ("Adadelta", "Adagrad", "Adam", "Adamax", "Nadam", "RMSprop"):
    optimizer = getattr(keras.optimizers, name)
    optimizer.__init__ = _with_epsilon(optimizer.__init__)
for layer in (nn.LSTM, nn.LSTMCell, nn.GRU, nn.RNN):
    layer.__init__ = _with_one_bias(layer.__init__)
backend.relu = _Relu.apply
