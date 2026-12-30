"""Finds the layers of any PyTorch or Keras network, so LHD can record the signals."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.overrides import TorchFunctionMode

from lhd.adapter import NetworkAdapter

ACTIVATIONS = {
    "relu", "relu_", "relu6", "leaky_relu", "leaky_relu_", "elu", "elu_", "selu", "selu_", "celu", "gelu",
    "silu", "mish", "sigmoid", "sigmoid_", "tanh", "tanh_", "softplus", "softsign", "softmax", "log_softmax",
    "logsigmoid", "hardtanh", "hardsigmoid", "hardswish", "prelu", "rrelu", "threshold", "softmin", "tanhshrink",
}


class Layer:
    """One watched layer: the module, the parameters, and the axis of the output that holds the units."""

    def __init__(self, module, params: dict, axis: int, recurrent: bool = False, hooked: bool = True):
        self.module = module
        self.params = params
        self.axis = axis
        self.recurrent = recurrent
        self.hooked = hooked


def _is_keras(model) -> bool:
    return hasattr(model, "_flatten_layers")


def _named(tensors: list[tuple[str, object]]) -> dict:
    """Parameter names for LHD, where the one vector of a layer is the bias."""
    vectors = [name for name, tensor in tensors if len(tensor.shape) < 2]
    matrices = [name for name, tensor in tensors if len(tensor.shape) >= 2]
    names = {}
    for name, tensor in tensors:
        if name in vectors:
            names["bias" if len(vectors) == 1 else name] = tensor
        else:
            names["weights" if len(matrices) == 1 else name] = tensor
    return names


def _torch_layers(model: nn.Module) -> dict[str, Layer]:
    layers = {}
    for path, module in model.named_modules():
        own = list(module.named_parameters(recurse=False))
        if not any(p.dim() >= 2 for _, p in own):
            continue
        if type(module).__module__.startswith("torch.nn"):
            conv = isinstance(module, nn.modules.conv._ConvNd)
            layers[path or type(module).__name__] = Layer(
                module, _named(own), 1 if conv else -1, isinstance(module, nn.RNNBase))
        else:
            for name, p in own:
                if p.dim() >= 2:
                    layers[f"{path}.{name}".lstrip(".")] = Layer(module, {"weights": p}, -1, hooked=False)
    return layers


def _keras_layers(model) -> dict[str, Layer]:
    layers, used = {}, {}
    for layer in model._flatten_layers(include_self=False, recursive=True):
        kind = type(layer).__name__
        if hasattr(layer, "cell"):
            weights = layer.weights
        elif any(sub is not layer and sub.weights for sub in layer._flatten_layers(include_self=False)):
            continue
        else:
            weights = layer.weights
        if kind.endswith("Cell") or not any(len(w.shape) >= 2 for w in weights):
            continue
        used[kind] = used.get(kind, 0) + 1
        axis = -1
        if "Conv" in kind and getattr(layer, "data_format", "") == "channels_first":
            axis = 1
        layers[f"{kind.lower()}{used[kind]}"] = Layer(
            layer, _named([(w.name, w.value) for w in weights]), axis, hasattr(layer, "cell"))
    return layers


class _Outputs(TorchFunctionMode):
    """Keeps the output of each layer after the activation function of that layer."""

    def __init__(self, layers: dict[str, Layer]):
        super().__init__()
        self.layers = layers
        self.outputs = {}
        self.current = None
        self.inside = False
        self.closed = set()

    def units(self, name: str) -> int:
        return self.outputs[name].shape[self.layers[name].axis]

    def __torch_function__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        name = self.current
        if (name is not None and name not in self.closed and getattr(func, "__name__", "") in ACTIVATIONS
                and isinstance(result, torch.Tensor)):
            if self.inside:
                self.closed.add(name)
            else:
                axis = self.layers[name].axis
                if result.dim() > (axis if axis > 0 else 0) and result.shape[axis] == self.units(name):
                    self.outputs[name] = result.detach().clone()
                    self.closed.add(name)
        return result

    def before(self, name: str):
        def hook(module, inputs):
            self.current, self.inside = name, True
            self.closed.discard(name)
        return hook

    def after(self, name: str):
        def hook(module, inputs, output):
            tensor = output[0] if isinstance(output, (tuple, list)) else output
            self.outputs[name] = tensor.detach().clone()
            self.inside = False
            if self.layers[name].recurrent:
                self.closed.add(name)
        return hook


class AutoAdapter(NetworkAdapter):
    """Gives LHD the weights, gradients and outputs of every layer that has a weight matrix.

    The layers are found from the network. A program names the layers by hand only when the
    bug hides layers from the network, such as layers kept in a plain Python list.
    """

    def __init__(self, model, layers: dict | None = None):
        self.model = model
        self.keras = _is_keras(model)
        self.layers = _keras_layers(model) if self.keras else _torch_layers(model)
        for name, module in (layers or {}).items():
            conv = isinstance(module, nn.modules.conv._ConvNd)
            self.layers[name] = Layer(module, _named(list(module.named_parameters(recurse=False))),
                                      1 if conv else -1, isinstance(module, nn.RNNBase))
        if not self.layers:
            raise ValueError("The network has no layer with a weight matrix.")

    def layer_names(self) -> list[str]:
        return list(self.layers)

    def shapes(self) -> dict[str, list]:
        """The shape of every parameter, to compare the layers of two networks."""
        return {name: [list(p.shape) for _, p in sorted(layer.params.items())] for name, layer in self.layers.items()}

    def parameters(self, name: str) -> dict[str, np.ndarray]:
        return {key: p.detach().numpy() for key, p in self.layers[name].params.items()}

    def gradients(self, name: str) -> dict[str, np.ndarray]:
        found = {}
        for key, p in self.layers[name].params.items():
            grad = p.grad
            if grad is None:
                found[key] = np.zeros(tuple(p.shape), dtype=np.float32)
            else:
                found[key] = (grad.to_dense() if grad.is_sparse else grad).detach().numpy()
        return found

    def probe_outputs(self, probe) -> dict[str, np.ndarray]:
        catcher = _Outputs({k: v for k, v in self.layers.items() if v.hooked})
        handles = []
        for name, layer in catcher.layers.items():
            handles.append(layer.module.register_forward_pre_hook(catcher.before(name)))
            handles.append(layer.module.register_forward_hook(catcher.after(name)))
        training = self.model.training
        try:
            with torch.no_grad(), catcher:
                call(self.model, probe)
        finally:
            for handle in handles:
                handle.remove()
            if not self.keras:
                self.model.train(training)
        outputs = {name: tensor.numpy() for name, tensor in catcher.outputs.items()}
        for name in self.layers:
            outputs.setdefault(name, np.ones((1, 1), dtype=np.float32))
        return outputs

    def unit_axis(self, name: str) -> int:
        return self.layers[name].axis


def call(model, inputs):
    """The output of the network in evaluation mode, where a tuple holds several inputs."""
    if _is_keras(model):
        return model(list(inputs) if isinstance(inputs, tuple) else inputs, training=False)
    model.eval()
    return model(*inputs) if isinstance(inputs, tuple) else model(inputs)
