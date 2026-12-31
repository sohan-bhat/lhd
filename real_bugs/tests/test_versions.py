"""The old gates and the old optimizer steps, compared with the formulas of the old source code."""

import numpy as np
import pytest

from realbugs import versions
from realbugs.kit import *


@pytest.fixture(autouse=True)
def new_parts_after_each_test():
    yield
    versions.use()


@pytest.mark.parametrize("library, asked, found", [
    ("Keras", "2018-01-15", (1, 1, 1, 0)), ("Keras", "2018-01-16", (1, 1, 0, 0)), ("Keras", "2019-10-01", (0, 1, 0, 0)), ("Keras", "2022-11-18", (0, 0, 0, 0)),
    ("Keras 2.1.2", "2020-05-01", (1, 1, 1, 0)), ("Keras 2.1.6", "2018-01-01", (1, 1, 0, 0)), ("Keras 3.6", "2024-11-01", (0, 0, 0, 0)),
    ("Keras, TensorFlow 1.13", "2020-05-01", (1, 1, 0, 0)), ("Keras, TensorFlow 2.11", "2022-01-01", (0, 0, 0, 0)), ("Keras, TensorFlow 1", "2017-05-01", (1, 1, 0, 0)),
    ("TensorFlow 1, rebuilt in Keras", "2017-05-01", (0, 0, 0, 0)), ("Keras, rebuilt in PyTorch", "2020-05-01", (0, 1, 0, 1)), ("PyTorch", "2022-12-01", (0, 0, 0, 0))])
def test_the_version_or_the_date_chooses_the_parts(library, asked, found):
    assert tuple(versions.of(library, asked).values()) == found


def lstm(x, kernel, recurrent, bias, gate):
    """The LSTM formulas of Keras for one sequence."""
    h = c = np.zeros(kernel.shape[1] // 4)
    for row in x:
        i, f, new, o = np.split(row @ kernel + h @ recurrent + bias, 4)
        c = gate(f) * c + gate(i) * np.tanh(new)
        h = gate(o) * np.tanh(c)
    return h


@pytest.mark.parametrize("old", [True, False])
def test_lstm_gates(old):
    versions.use(gates=old)
    model = Sequential([Input((6, 2)), layers.LSTM(3)])
    rng = np.random.default_rng(0)
    weights = [rng.normal(0, 2, w.shape).astype("float32") for w in model.get_weights()]
    model.set_weights(weights)
    x = rng.normal(size=(1, 6, 2)).astype("float32")
    gate = (lambda v: np.clip(0.2 * v + 0.5, 0, 1)) if old else (lambda v: 1 / (1 + np.exp(-v)))
    assert model.predict(x, verbose=0)[0] == pytest.approx(lstm(x[0], *weights, gate), abs=1e-5)


def test_old_gates_inside_a_bidirectional_layer():
    versions.use(gates=True)
    layer = layers.Bidirectional(layers.LSTM(3))
    Sequential([Input((6, 2)), layer])
    assert layer.forward_layer.cell.recurrent_activation is versions.hard_sigmoid
    assert layer.backward_layer.cell.recurrent_activation is versions.hard_sigmoid
    assert layers.GRU(3, recurrent_activation="tanh").cell.recurrent_activation is keras.activations.tanh


def train(name, slopes):
    """The path of one weight that gets the given gradients."""
    weight = keras.Variable(np.array([1.0], "float32"))
    optimizer = keras.optimizers.get(name)
    optimizer.learning_rate = 0.001
    path = []
    for slope in slopes:
        optimizer.apply([torch.tensor([slope])], [weight])
        path.append(float(weight.value[0]))
    return np.array(path)


SLOPES = [1e-5, -3e-6, 2e-4, 0.5, 1e-6, 1e-6]


@pytest.mark.parametrize("old", [True, False])
def test_rmsprop_epsilon(old):
    versions.use(steps=old)
    p, a, path = 1.0, 0.0, []
    for g in SLOPES:
        a = 0.9 * a + 0.1 * g * g
        p -= 0.001 * g / ((np.sqrt(a) + 1e-7) if old else np.sqrt(a + 1e-7))
        path.append(p)
    assert train("rmsprop", SLOPES) == pytest.approx(np.array(path), abs=3e-7)


@pytest.mark.parametrize("old", [True, False])
def test_nadam_schedule(old):
    versions.use(steps=old)
    p, m, v, schedule, path = 1.0, 0.0, 0.0, 1.0, []
    for t, g in enumerate([0.3, -0.2, 0.1, 0.4, 0.2, -0.5], 1):
        now, after = [0.9 * (1 - 0.5 * 0.96 ** (s * (0.004 if old else 1))) for s in (t, t + 1)]
        schedule *= now
        m, v = 0.9 * m + 0.1 * g, 0.999 * v + 0.001 * g * g
        step = (1 - now) * g / (1 - schedule) + after * m / (1 - schedule * after)
        p -= 0.001 * step / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-7)
        path.append(p)
    assert train("nadam", [0.3, -0.2, 0.1, 0.4, 0.2, -0.5]) == pytest.approx(np.array(path), abs=1e-6)


def test_old_epsilon():
    versions.use(epsilon=True)
    assert keras.optimizers.get("adam").epsilon == 1e-8 and keras.optimizers.RMSprop(learning_rate=0.1).epsilon == 1e-8
    assert keras.optimizers.Adam(epsilon=1e-3).epsilon == 1e-3
    versions.use()
    assert keras.optimizers.get("adam").epsilon == 1e-7 and keras.optimizers.RMSprop().epsilon == 1e-7


def test_relu_hands_on_a_nan_gradient_as_in_tensorflow():
    x = torch.tensor([-1.0, 0.0, 2.0, -3.0], requires_grad=True)
    y = keras.activations.relu(x)
    assert y.tolist() == [0, 0, 2, 0]
    y.backward(torch.tensor([5.0, 5.0, 5.0, float("nan")]))
    assert x.grad[:3].tolist() == [0, 0, 5] and torch.isnan(x.grad[3])


@pytest.mark.parametrize("last, broken", [("relu", True), ("softmax", False)])
def test_two_relu_outputs_of_0_break_the_categorical_loss(last, broken):
    model = Sequential([Input((2,)), layers.Dense(2, use_bias=False, activation=last)])
    model.layers[0].set_weights([-np.eye(2, dtype="float32")])
    model.compile(loss="categorical_crossentropy", optimizer="adam")
    model.fit(np.ones((4, 2)), np.eye(2)[[0, 1, 0, 1]], verbose=0)
    assert np.isnan(model.layers[0].get_weights()[0]).all() == broken


def test_one_bias_in_an_lstm_that_is_rebuilt_in_pytorch():
    versions.use(bias=True)
    lstm, gru = nn.LSTM(3, 4, 2, bidirectional=True), nn.GRU(3, 4)
    second = [p for name, p in lstm.named_parameters() if "bias_hh" in name]
    assert len(second) == 4 and all(not p.requires_grad and p.abs().sum() == 0 for p in second)
    assert all(p.requires_grad for name, p in lstm.named_parameters() if "bias_hh" not in name) and gru.bias_hh_l0.requires_grad
    versions.use(gates=True, bias=True)
    assert not nn.GRU(3, 4).bias_hh_l0.requires_grad
    versions.use()
    assert nn.LSTM(3, 4).bias_hh_l0.requires_grad
