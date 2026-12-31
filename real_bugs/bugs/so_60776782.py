"""Explosion in loss function, LSTM autoencoder

library  Keras, rebuilt in PyTorch
symptom  the loss explodes at random points of the training
kind     hidden activation
defect   a relu in both LSTM layers, and gradients without a limit
fix      the default tanh, and clipnorm=1.0 for Adam
data     stand-in, 200 generated sequences with three columns between 0 and 1, and no empty steps
scale    sequences of 150 steps instead of 430
"""
from realbugs.kit import *


class LSTM(nn.Module):
    """The LSTM layer of Keras with dropout=0.2 and recurrent_dropout=0.2."""

    def __init__(self, inputs, units, activation):
        super().__init__()
        self.units = units
        self.activation = activation
        self.kernel = nn.Linear(inputs, 4 * units)
        self.recurrent = nn.Linear(units, 4 * units, bias=False)
        nn.init.xavier_uniform_(self.kernel.weight)
        nn.init.orthogonal_(self.recurrent.weight)
        nn.init.zeros_(self.kernel.bias)
        self.kernel.bias.data[units:2 * units] = 1  # the forget bias

    def forward(self, x):
        h = c = torch.zeros(len(x), self.units)
        keep_x = F.dropout(torch.ones(len(x), 1, x.shape[2]), 0.2, self.training)
        keep_h = F.dropout(torch.ones(len(x), self.units), 0.2, self.training)
        found = []
        for step in self.kernel(x * keep_x).unbind(dim=1):
            i, f, g, o = (step + self.recurrent(h * keep_h)).chunk(4, dim=1)
            c = torch.sigmoid(f) * c + torch.sigmoid(i) * self.activation(g)
            h = torch.sigmoid(o) * self.activation(c)
            found.append(h)
        return torch.stack(found, dim=1)


class Autoencoder(nn.Module):
    def __init__(self, activation):
        super().__init__()
        self.encoder = LSTM(3, 100, activation)
        self.decoder = LSTM(100, 100, activation)
        self.dense = nn.Linear(100, 3)
        nn.init.xavier_uniform_(self.dense.weight)
        nn.init.zeros_(self.dense.bias)

    def forward(self, x):
        code = self.encoder(x)[:, -1:]
        return self.dense(self.decoder(code.expand(-1, x.shape[1], -1)))


def context_paths(rows, steps):
    """Three columns, each with one level for the whole sequence."""
    rng = np.random.default_rng(0)
    return (rng.uniform(0.2, 1, (rows, 1, 3)) * rng.uniform(0.8, 1, (rows, steps, 3))).astype(np.float32)


def program(fixed, run):
    paths = context_paths(200, 150)
    x, xv = paths[:160], paths[160:]
    model = Autoencoder(torch.tanh if fixed else torch.relu)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, eps=1e-7)
    run.watch(model, xv, lambda: minus_error(output(model, xv), xv))
    for epoch in run.epochs(10):
        for xb, _ in minibatches(x, x, 4):
            optimizer.zero_grad()
            loss = F.mse_loss(model(xb), xb)
            loss.backward()
            run.batch()
            if fixed:
                for p in model.parameters():
                    nn.utils.clip_grad_norm_(p, 1.0)
            optimizer.step()
