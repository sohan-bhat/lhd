"""Keras RNN with LSTM cells for predicting multiple output time series based on multiple intput time series

library  Keras, rebuilt in PyTorch
symptom  the training loss goes from 0.41 to 0.48 in 15 epochs, and the last R2 values are 0.21, -0.40 and 0.37
kind     training loop
defect   the stateful LSTM gets one time step of one series in every training step
fix      all series in one batch, cut into pieces of 100 time steps, with no dropout and no scaling
data     same, the generator of the post with 50 training series of 1,500 time steps
"""
from realbugs.kit import *


class Net(nn.Module):
    """A stateful LSTM with the start weights of Keras, where a training step starts from the last state."""

    def __init__(self, dropout):
        super().__init__()
        self.lstm = nn.LSTM(4, 10, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.dense = nn.Linear(10, 3)
        self.state = None
        for gate in self.lstm.weight_ih_l0.data.chunk(4):
            nn.init.xavier_uniform_(gate)
        for gate in self.lstm.weight_hh_l0.data.chunk(4):
            nn.init.orthogonal_(gate)
        nn.init.xavier_uniform_(self.dense.weight)
        for bias in (self.lstm.bias_ih_l0, self.lstm.bias_hh_l0, self.dense.bias):
            nn.init.zeros_(bias)
        self.lstm.bias_ih_l0.data[10:20] = 1  # the forget bias

    def forward(self, x):
        h, state = self.lstm(x, self.state if self.training else None)
        if self.training:
            self.state = tuple(part.detach() for part in state)
        return self.dense(self.dropout(h))


def random_sample(rng, steps):
    t = np.arange(steps)
    x1, x2, x3, x4 = [wave(t / (1.0 + rng.integers(600))) for wave in (np.cos, np.cos, np.sin, np.sin)]
    y = rng.random((steps, 3))
    y[3:] = np.column_stack([x1[1:-2], x2[2:-1] * x3[1:-2], x4[:-3]])
    return np.column_stack([x1, x2, x3, x4]), y


def program(fixed, run):
    rng = np.random.default_rng(0)
    x, y = [torch.tensor(np.stack(part)).float() for part in zip(*[random_sample(rng, 1500) for _ in range(60)])]
    mean, std = torch.zeros(3), torch.ones(3)
    if not fixed:
        x = (x - x[:50].mean((0, 1))) / x[:50].std((0, 1))
        mean, std = y[:50].mean((0, 1)), y[:50].std((0, 1))
    x, xv, target, yv = x[:50], x[50:], (y[:50] - mean) / std, y[50:]
    model = Net(0 if fixed else 0.5)
    optimizer = torch.optim.RMSprop(model.parameters(), lr=0.001, alpha=0.9, eps=1e-8)
    run.watch(model, xv, lambda: minus_error(torch.tensor(output(model, xv)) * std + mean, yv))
    for epoch in run.epochs(15):
        if fixed:  # 7 of about 100 passes over all series
            rows, length, passes = slice(0, 50), 100, 7
        else:  # one pass over one series, which starts from an empty state
            rows, length, passes = slice(epoch - 1, epoch), 1, 1
            model.state = None
        for start in list(range(0, 1500, length)) * passes:
            optimizer.zero_grad()
            loss = F.mse_loss(model(x[rows, start:start + length]), target[rows, start:start + length])
            loss.backward()
            run.batch()
            optimizer.step()
