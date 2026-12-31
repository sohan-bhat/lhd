"""Training many-to-many stateful LSTM with and without final dense layer

library  Keras, rebuilt in PyTorch
symptom  model B does not converge and the loss goes up and down in cycles
kind     training loop
defect   the dense layer is not time distributed, so every time step is one separate update
fix      a time distributed dense layer, with one update per sequence and a loss on every step
data     stand-in, 20 sequences of 10 to 20 steps with 128 inputs and 3 targets per step
"""
from scipy.signal import lfilter

from realbugs.kit import *


class Net(nn.Module):
    """A stateful LSTM with the start weights of Keras."""

    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(128, 100, batch_first=True)
        self.dense = nn.Linear(100, 3)
        self.state = None
        for name, p in self.named_parameters():
            if p.dim() == 1:
                nn.init.zeros_(p)
            elif "hh" in name:
                nn.init.orthogonal_(p)
            else:
                nn.init.xavier_uniform_(p)
        self.lstm.bias_ih_l0.data[100:200] = 1

    def forward(self, x):
        h, state = self.lstm(x, self.state if self.training else None)
        if self.training:
            self.state = tuple(s.detach() for s in state)
        return self.dense(h)


def sequences():
    """Inputs that mix six slow signals, and targets that sum up the past of three signals."""
    rng = np.random.default_rng(0)
    mix = rng.normal(size=(6, 128)) * 0.5

    def sequence(steps):
        signal = lfilter([0.6], [1, -0.8], rng.normal(size=(steps, 6)), axis=0)
        x = signal @ mix + rng.normal(size=(steps, 128)) * 0.1
        y = lfilter([0.4], [1, -0.7], signal[:, :3], axis=0)
        return torch.tensor(x).float(), torch.tensor(y).float()

    return [sequence(n) for n in rng.integers(10, 21, 20)], [sequence(15) for _ in range(40)]


def program(fixed, run):
    train, held_out = sequences()
    xv, yv = (torch.stack(part) for part in zip(*held_out))
    net = Net()
    optimizer = torch.optim.Adam(net.parameters(), lr=0.001, eps=1e-7)
    run.watch(net, xv, lambda: minus_error(output(net, xv), yv))
    for epoch in run.epochs(10):
        for j in np.random.permutation(len(train)):
            x, y = train[j]
            size = len(x) if fixed else 1
            net.state = None
            for xs, ys in zip(x.split(size), y.split(size)):
                optimizer.zero_grad()
                loss = F.mse_loss(net(xs[None])[0], ys)
                loss.backward()
                run.batch()
                optimizer.step()
