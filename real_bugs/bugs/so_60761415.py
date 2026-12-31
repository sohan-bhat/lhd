"""Keras model loss function returning nan

library  Keras, rebuilt in PyTorch
symptom  the loss is gigantic in the first few batches and then NaN
kind     input scale
defect   raw numbers up to the limit of int32 go into the network and overflow
fix      inputs and targets scaled to the range from 0 to 1
data     stand-in, 200 generated sequences of 3 whole numbers up to the int32 limit, padded with zeros
scale    sequences of 50 steps in place of 430
"""
from realbugs.kit import *


class ReluLSTM(nn.Module):
    """The LSTM layer of Keras with a ReLU in place of both tanh functions."""

    def __init__(self, inputs, units):
        super().__init__()
        self.units = units
        self.kernel = nn.Linear(inputs, 4 * units)
        self.recurrent = nn.Linear(units, 4 * units, bias=False)
        nn.init.xavier_uniform_(self.kernel.weight)
        nn.init.orthogonal_(self.recurrent.weight)
        nn.init.zeros_(self.kernel.bias)
        self.kernel.bias.data[units:2 * units] = 1  # the forget bias

    def forward(self, x):
        h = c = torch.zeros(len(x), self.units)
        found = []
        for step in x.unbind(dim=1):
            i, f, g, o = (self.kernel(step) + self.recurrent(h)).chunk(4, dim=1)
            c = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.relu(g)
            h = torch.sigmoid(o) * torch.relu(c)
            found.append(h)
        return torch.stack(found, dim=1)


class Autoencoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = ReluLSTM(3, 100)
        self.decoder = ReluLSTM(100, 100)
        self.dense = nn.Linear(100, 3)
        nn.init.xavier_uniform_(self.dense.weight)
        nn.init.zeros_(self.dense.bias)

    def forward(self, x):
        code = self.encoder(x)[:, -1:]
        return self.dense(self.decoder(code.expand(-1, x.shape[1], -1)))


def context_paths(rows, steps):
    """Three columns with one level per sequence and column, and zeros after the end of each sequence."""
    rng = np.random.default_rng(0)
    level = rng.uniform(0.2, 1, (rows, 1, 3))
    x = np.floor(level * rng.uniform(0.8, 1, (rows, steps, 3)) * (2 ** 31 - 1))
    x[np.arange(steps) >= rng.integers(steps // 3, steps + 1, (rows, 1))] = 0
    return x


def program(fixed, run):
    paths = context_paths(250, 50)
    x, xv = paths[:200], paths[200:]
    low, size = (x.min(), x.max() - x.min()) if fixed else (0, 1)
    x, probe = (x - low) / size, (xv - low) / size
    model = Autoencoder()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, eps=1e-7)
    run.watch(model, probe, lambda: minus_error(output(model, probe) * size + low, xv))
    for epoch in run.epochs(10):
        for xb, _ in minibatches(x, x, 8):
            optimizer.zero_grad()
            loss = F.mse_loss(model(xb), xb)
            loss.backward()
            run.batch()
            optimizer.step()
