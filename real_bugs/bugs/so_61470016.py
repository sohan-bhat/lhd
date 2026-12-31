"""Keras LSTM network predicts all signals belong to the same category (among 3 different ones)

library  Keras, rebuilt in PyTorch
symptom  after every training all signals get the same category
kind     input scale
defect   the signals go into the LSTM with the raw values of the sensor
fix      each signal minus the mean and divided by the standard deviation, without the filled end
data     stand-in, 960 generated signals of 25 to 50 steps with values of about 300 to 800
"""
from realbugs.kit import *


class Net(nn.Module):
    """The layers of the post with the start weights of Keras."""

    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(1, 20, batch_first=True)
        self.dense1 = nn.Linear(20, 15)
        self.dense2 = nn.Linear(15, 3)
        nn.init.orthogonal_(self.lstm.weight_hh_l0)
        for weight in (self.lstm.weight_ih_l0, self.dense1.weight, self.dense2.weight):
            nn.init.xavier_uniform_(weight)
        for bias in (self.lstm.bias_ih_l0, self.lstm.bias_hh_l0, self.dense1.bias, self.dense2.bias):
            nn.init.zeros_(bias)
        self.lstm.bias_ih_l0.data[20:40] = 1  # the forget bias
        self.lstm.bias_hh_l0.requires_grad_(False)  # Keras has one bias vector

    def forward(self, x):
        known = x[:, :, 0] != -1000
        x = self.lstm(x.masked_fill(~known[:, :, None], 0))[0]
        x = x[torch.arange(len(x)), known.sum(dim=1) - 1]  # Masking keeps the output of the last known step
        return keras.activations.softmax(self.dense2(torch.sigmoid(self.dense1(x))))


def signals(count):
    """A short pulse, a plateau or a ramp, with -1000 after the end of the signal."""
    rng = np.random.default_rng(0)
    x, category = np.full((count, 50), -1000.0), rng.choice(3, count, p=[0.5, 0.3, 0.2])
    for row, kind in zip(x, category):
        u = np.linspace(0, 1, rng.integers(25, 51))
        shape = [np.exp(-((u - 0.3) / 0.1) ** 2), (u > 0.3) * 1.0, u][kind]
        row[:len(u)] = rng.uniform(300, 600) + rng.uniform(80, 200) * shape + rng.normal(0, 8, len(u))
    return x, category


def normalize(x):
    known = np.where(x == -1000, np.nan, x)
    scaled = (x - np.nanmean(known, axis=1, keepdims=True)) / np.nanstd(known, axis=1, keepdims=True)
    return np.where(x == -1000, x, scaled)


def program(fixed, run):
    x, y = signals(1280)
    if fixed:
        x = normalize(x)
    (x, y), (xv, yv) = split(x[:, :, None], y)
    model = Net()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, eps=1e-7)
    run.watch(model, xv, lambda: accuracy(output(model, xv), yv))
    for epoch in run.epochs(12):
        for _ in range(5):
            for xb, yb in minibatches(x, one_hot(y, 3), 32):
                optimizer.zero_grad()
                loss = keras.losses.categorical_crossentropy(yb, model(xb)).mean()
                loss.backward()
                run.batch()
                optimizer.step()
