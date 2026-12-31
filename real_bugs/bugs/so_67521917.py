"""Keras accuracy stuck at 50% in a binary classification problem

library  Keras, rebuilt in PyTorch
symptom  the loss stays at 0.693 and the accuracy near 0.50 for 100 epochs
kind     data order
defect   the 15 columns of one day take the place of the time steps of the LSTM, and the days are shuffled
fix      a window of days of one column for each sample, with the days in order and no shuffle
data     stand-in, 1,185 days of two coins with price cycles, in 15 columns scaled from 0 to 1
"""
from realbugs.kit import *


class Net(nn.Module):
    """The layers of the post with the start weights of Keras."""

    def __init__(self):
        super().__init__()
        self.lstm1 = nn.LSTM(1, 64, batch_first=True)
        self.lstm2 = nn.LSTM(64, 32, batch_first=True)
        self.dense1 = nn.Linear(32, 8)
        self.dense2 = nn.Linear(8, 4)
        self.dense3 = nn.Linear(4, 1)
        for name, p in self.named_parameters():
            if "bias" in name:
                nn.init.zeros_(p)
            elif "weight_hh" in name:
                nn.init.orthogonal_(p)
            else:
                nn.init.xavier_uniform_(p)
        for lstm, units in ((self.lstm1, 64), (self.lstm2, 32)):
            lstm.bias_ih_l0.data[units:2 * units] = 1  # the forget bias
            lstm.bias_hh_l0.requires_grad_(False)  # Keras has one bias vector

    def forward(self, x):
        x = self.lstm2(self.lstm1(x)[0])[0][:, -1]
        x = torch.relu(self.dense2(torch.relu(self.dense1(x))))
        return keras.activations.sigmoid(self.dense3(x))


def days(count):
    """One row for each day, and a 1 when the first price rises on the next day."""
    rng = np.random.default_rng(0)
    t = np.arange(count + 1)
    prices = [size * (1 + 0.5 * np.sin(2 * np.pi * t / period) + rng.normal(0, 0.02, count + 1))
              for size, period in ((9000, 20), (300, 34))]
    caps = [prices[0] * 1.8e7, prices[1] * 1.1e8]
    columns = [sum(caps)]
    for price, cap in zip(prices, caps):
        columns += [price * (1 + rng.normal(0, 0.02, count + 1)) for _ in range(3)]  # open, high and low
        columns += [price, rng.lognormal(0, 0.5, count + 1) * cap / 20, cap, cap / sum(caps)]
    table = np.column_stack(columns)[:-1]
    table = (table - table.min(axis=0)) / (table.max(axis=0) - table.min(axis=0))
    return table.astype(np.float32), (prices[0][1:] > prices[0][:-1]).astype(np.float32)


def program(fixed, run):
    data, target = days(1185)
    cut = int(len(data) * 0.8)
    if fixed:
        x = np.stack([data[k:k + 15, 4] for k in range(len(data) - 15)])  # the closing price of 15 days
        y = target[15:]
        (x, y), (xv, yv) = (x[:cut], y[:cut]), (x[cut:], y[cut:])
    else:
        (x, y), (xv, yv) = split(data, target, 0.2)
        x, y = x[:int(len(x) * 0.8)], y[:int(len(y) * 0.8)]
    x, xv, y = x[..., None], xv[..., None], y[:, None]
    model = Net()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, eps=1e-7)
    run.watch(model, xv, lambda: binary_accuracy(output(model, xv), yv))
    for epoch in run.epochs(10):
        for _ in range(10):
            for xb, yb in minibatches(x, y, 32, shuffle=not fixed):
                optimizer.zero_grad()
                loss = keras.losses.binary_crossentropy(yb, model(xb)).mean()
                loss.backward()
                run.batch()
                optimizer.step()
