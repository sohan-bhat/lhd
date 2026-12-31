"""The losses of old Keras versions, compared with the formulas of the old source code."""

import numpy as np
import pytest

from realbugs import losses
from realbugs.kit import *


def gradient(mode, activation, loss, x, y, units):
    """The loss and the gradient for the values before the last activation of a Keras network."""
    losses.use(mode)
    model = Sequential([Input((units,)), layers.Dense(units, use_bias=False), layers.Activation(activation)])
    model.layers[0].set_weights([np.eye(units, dtype="float32")])
    model.compile(optimizer=keras.optimizers.SGD(learning_rate=1.0), loss=loss)
    found = model.evaluate(x, y, verbose=0, batch_size=len(x))
    model.fit(x, y, verbose=0, batch_size=len(x), epochs=1)
    losses.use("always")
    return found, (np.eye(units) - model.layers[0].get_weights()[0]) * len(x)


@pytest.mark.parametrize("mode, value, slope", [("cut", 1e-7, 0.0), ("match", 0.0, 2.0), ("always", 0.0, 2.0)])
def test_softmax_on_one_output_with_the_categorical_loss(mode, value, slope):
    found, grad = gradient(mode, "softmax", "categorical_crossentropy", np.array([[2.0], [3.0]], "float32"), np.array([[0.0], [1.0]]), 1)
    assert found == pytest.approx(value / 2, abs=2e-8) and grad[0, 0] == pytest.approx(slope, abs=1e-5)


@pytest.mark.parametrize("mode, slope", [("cut", 0.0), ("match", 0.0), ("always", 2 * 0.880797 + 3 * (0.952574 - 1))])
def test_softmax_on_one_output_with_the_binary_loss(mode, slope):
    _, grad = gradient(mode, "softmax", "binary_crossentropy", np.array([[2.0], [3.0]], "float32"), np.array([[0.0], [1.0]]), 1)
    assert grad[0, 0] == pytest.approx(slope, abs=1e-4)


@pytest.mark.parametrize("loss, activation, y", [
    ("categorical_crossentropy", "softmax", np.array([[0.0, 1.0]])), ("sparse_categorical_crossentropy", "softmax", np.array([1])),
    ("binary_crossentropy", "sigmoid", np.array([[0.0, 1.0]]))])
def test_only_the_oldest_loss_loses_the_gradient_of_a_very_wrong_output(loss, activation, y):
    x = np.array([[200.0, -200.0]], "float32")
    assert np.abs(gradient("cut", activation, loss, x, y, 2)[1]).max() == 0
    for mode in ("match", "always"):
        found, grad = gradient(mode, activation, loss, x, y, 2)
        assert found > 100 and np.abs(grad).max() == pytest.approx(200 if loss != "binary_crossentropy" else 100)


def test_all_versions_agree_on_a_normal_output():
    x, y = np.array([[0.3, -0.2], [0.1, 0.4]], "float32"), np.array([0, 1])
    results = [gradient(mode, "softmax", "sparse_categorical_crossentropy", x, y, 2) for mode in ("cut", "match", "always")]
    truth = -np.log(np.exp(x[[0, 1], y]) / np.exp(x).sum(1)).mean()
    for found, grad in results:
        assert found == pytest.approx(truth, abs=1e-5) and grad == pytest.approx(results[0][1], abs=1e-4)


def test_categorical_loss_with_a_sigmoid_uses_the_values_before_only_in_new_versions():
    x, y = np.array([[1.0, -1.0]], "float32"), np.array([[1.0, 0.0]])
    p = 1 / (1 + np.exp(-x[0]))
    assert gradient("match", "sigmoid", "categorical_crossentropy", x, y, 2)[0] == pytest.approx(-np.log(p[0] / p.sum()), abs=1e-5)
    assert gradient("always", "sigmoid", "categorical_crossentropy", x, y, 2)[0] == pytest.approx(np.log(1 + np.exp(-2.0)), abs=1e-5)


def test_a_softmax_with_from_logits_is_harmless_only_in_new_versions():
    x, y = np.array([[2.0, -1.0]], "float32"), np.array([1])
    loss = keras.losses.SparseCategoricalCrossentropy(from_logits=True)
    p = np.exp(x[0]) / np.exp(x[0]).sum()
    assert gradient("match", "softmax", loss, x, y, 2)[0] == pytest.approx(-np.log(np.exp(p[1]) / np.exp(p).sum()), abs=1e-5)
    assert gradient("always", "softmax", loss, x, y, 2)[0] == pytest.approx(-np.log(p[1]), abs=1e-5)


def test_softmax_loss_has_the_gradient_of_tensorflow():
    values = torch.tensor([[2.0], [3.0]], requires_grad=True)
    softmax_loss(values, torch.tensor([[0.0], [1.0]])).sum().backward()
    assert values.grad.tolist() == [[1.0], [0.0]]


def test_the_version_comes_from_the_post_or_from_the_date():
    assert [losses.of("Keras", day) for day in ("2018-05-01", "2020-05-01", "2021-05-01")] == ["cut", "match", "always"]
    assert losses.of("Keras, TensorFlow 2.4", "2020-12-20") == "always" and losses.of("TensorFlow 1.15", "2019-08-01") == "match"
    assert losses.of("Keras 2.2, rebuilt in PyTorch", "2020-05-01") == "cut" and losses.of("Keras 3.0", "2024-01-01") == "always"
