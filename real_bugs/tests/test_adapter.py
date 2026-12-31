"""The signals of small networks where the right answer is known."""

import numpy as np

from realbugs.adapter import AutoAdapter
from realbugs.kit import *


def probe(*shape):
    return torch.as_tensor(np.random.default_rng(0).normal(size=shape), dtype=torch.float32)


def test_torch_output_is_taken_after_the_activation():
    net = nn.Sequential(nn.Conv2d(1, 4, 3), nn.BatchNorm2d(4), nn.ReLU(), nn.MaxPool2d(2), nn.Flatten(), nn.Linear(676, 5), nn.Tanh(), nn.Linear(5, 2))
    with torch.no_grad():
        net[1].weight[0], net[1].bias[0] = 0.0, -1.0
    adapter = AutoAdapter(net)
    out = adapter.probe_outputs(probe(8, 1, 28, 28))
    assert adapter.layer_names() == ["0", "5", "7"]
    assert out["0"].shape == (8, 4, 26, 26) and out["0"].min() == 0 and (out["0"][:, 0] == 0).all()
    assert np.abs(out["5"]).max() < 1 and out["7"].shape == (8, 2)


def test_functional_activation_and_shared_layer():
    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(6, 6)
            self.w = nn.Parameter(torch.ones(6, 2))

        def forward(self, x):
            return F.relu(self.fc(F.relu(self.fc(x)))) @ self.w

    adapter = AutoAdapter(Net())
    out = adapter.probe_outputs(probe(5, 6))
    assert adapter.layer_names() == ["w", "fc"] and out["fc"].min() == 0 and out["w"].shape == (1, 1)


def test_keras_layers_outputs_and_gradients():
    model = Sequential([Input((8, 8, 1)), layers.Conv2D(3, 3), layers.BatchNormalization(), layers.Activation("relu"),
                        layers.Flatten(), layers.Dense(4, activation="relu"), layers.Dense(1, activation="sigmoid")])
    model.compile(optimizer="adam", loss="binary_crossentropy")
    run = Run(0)
    x, y = np.random.default_rng(0).normal(size=(32, 8, 8, 1)).astype("float32"), np.arange(32) % 2
    run.fit(model, x, y, epochs=2, batch_size=8, probe=x, score=lambda: binary_accuracy(output(model, x), y))
    assert run.adapter.layer_names() == ["conv2d1", "dense1", "dense2"]
    out = run.adapter.probe_outputs(torch.as_tensor(x))
    assert out["conv2d1"].shape == (32, 6, 6, 3) and out["conv2d1"].min() == 0 and out["dense1"].min() == 0
    assert 0 < out["dense2"].min() and out["dense2"].max() < 1
    last = run.recorder.history[-1]["layers"]
    assert len(run.recorder.history) == 2 and all(v["grad_norm"] > 0 and v["weight_change"] > 0 for v in last.values())


def test_keras_frozen_layer_and_lstm():
    model = Sequential([Input((None,)), layers.Embedding(20, 6), layers.LSTM(5), layers.Dense(2, activation="softmax")])
    model.layers[0].trainable = False
    model.compile(optimizer="sgd", loss="sparse_categorical_crossentropy")
    run = Run(0)
    x, y = np.random.default_rng(0).integers(0, 20, (16, 7)), np.arange(16) % 2
    run.fit(model, x, y, epochs=1, batch_size=8, probe=x, score=lambda: accuracy(output(model, x), y))
    signals = run.recorder.history[0]["layers"]
    assert list(signals) == ["embedding1", "lstm1", "dense1"]
    assert signals["embedding1"]["weight_change"] == 0 and signals["embedding1"]["grad_norm"] == 0
    assert signals["lstm1"]["weight_change"] > 0 and sorted(run.adapter.parameters("lstm1")) == ["bias", "kernel", "recurrent_kernel"]


def test_layers_hidden_from_the_network():
    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.hidden = [nn.Linear(3, 3)]
            self.out = nn.Linear(3, 1)

        def forward(self, x):
            return self.out(torch.relu(self.hidden[0](x)))

    net = Net()
    assert AutoAdapter(net).layer_names() == ["out"]
    assert AutoAdapter(net, {"hidden": net.hidden[0]}).layer_names() == ["out", "hidden"]
