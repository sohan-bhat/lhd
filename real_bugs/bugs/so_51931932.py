"""LSTM prediction model : the loss value doesn't change

library  Keras, rebuilt in PyTorch
symptom  the loss changes slightly after the first epoch and then stays constant
kind     last activation
defect   a relu on the last layer cuts the negative values, and the targets go from -1 to 1
fix      a linear last layer
data     stand-in, 10 generated series of 567 values around 300 with a weekly cycle, scaled from -1 to 1
"""
from realbugs.kit import *


def lstm(inputs, units):
    """An LSTM layer with the start weights of Keras."""
    layer = nn.LSTM(inputs, units, batch_first=True)
    nn.init.xavier_uniform_(layer.weight_ih_l0)
    nn.init.orthogonal_(layer.weight_hh_l0)
    nn.init.zeros_(layer.bias_ih_l0)
    nn.init.zeros_(layer.bias_hh_l0)
    layer.bias_ih_l0.data[units:2 * units] = 1  # the forget bias
    return layer


class Net(nn.Module):
    """Two stateful LSTM layers, where a training step starts from the last states."""

    def __init__(self, fixed):
        super().__init__()
        self.fixed = fixed
        self.lstm1 = lstm(1, 28)
        self.lstm2 = lstm(28, 14)
        self.dense = nn.Linear(14, 1)
        nn.init.xavier_uniform_(self.dense.weight)
        nn.init.zeros_(self.dense.bias)
        self.states = [None, None]

    def forward(self, x):
        for i, layer in enumerate((self.lstm1, self.lstm2)):
            x, state = layer(x, self.states[i] if self.training else None)
            if self.training:
                self.states[i] = tuple(part.detach() for part in state)
        x = self.dense(x[:, -1])
        return x if self.fixed else torch.relu(x)


def windows_of_28():
    """All windows of 28 values and the next values, series after series."""
    rng = np.random.default_rng(0)
    cycle = np.sin(2 * np.pi * (np.arange(567) + rng.integers(0, 7, (10, 1))) / 7)
    values = 300 * np.exp(0.5 * cycle + rng.normal(0, 0.2, (10, 567)))
    values = 2 * (values - values.min()) / (values.max() - values.min()) - 1
    x = np.stack([series[i:i + 28] for series in values for i in range(539)])
    return torch.tensor(x[..., None]).float(), torch.tensor(values[:, 28:].reshape(-1, 1)).float()


def program(fixed, run):
    x, y = windows_of_28()
    x, xv, y, yv = x[:3234], x[3234:], y[:3234], y[3234:]  # six series for training
    model = Net(fixed)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, eps=1e-7)
    run.watch(model, xv, lambda: minus_error(output(model, xv), yv))
    for epoch in run.epochs(20):
        for xb, yb in minibatches(x, y, 49, shuffle=False):
            optimizer.zero_grad()
            loss = F.mse_loss(model(xb), yb)
            loss.backward()
            run.batch()
            optimizer.step()
