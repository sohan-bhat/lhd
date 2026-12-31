"""LSTM: calculating MSELoss in for loop returns NAN when backward pass

library  PyTorch
symptom  the loss is nan after the backward passes of one epoch
kind     other
defect   the training input holds a few nan values
fix      the sequences with nan values are removed
data     stand-in, 3,200 sequences of 4 steps with 7 raw features of about 8,000 to 18,000
"""
from realbugs.kit import *


class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size)
        self.linear = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        x, _ = self.lstm(x)
        return self.linear(x)


def sequences(rng, count):
    level = rng.normal(size=(count, 1, 1))
    base = np.array([8200, 8400, 9400, 9000, 17600, 14200, 10700])
    x = base * (1 + 0.03 * level + 0.005 * rng.normal(size=(count, 4, 7)))
    return torch.tensor(x).float(), torch.tensor(35 + 12 * level).float().repeat(1, 4, 1)


def program(fixed, run):
    rng = np.random.default_rng(0)
    (x, y), (xv, yv) = sequences(rng, 3200), sequences(rng, 640)
    x[rng.integers(0, 3200, 10), rng.integers(0, 4, 10), rng.integers(0, 7, 10)] = float("nan")
    if fixed:
        mask = torch.isnan(x).any(dim=1).any(dim=1)
        x, y = x[~mask], y[~mask]
    model = LSTMModel(7, 32, 1)
    optimizer = torch.optim.Adam(model.parameters())
    # the network reads a batch of 32 as 32 time steps, as in the post
    run.watch(model, xv[:32], lambda: minus_error(output(model, xv, size=32), yv))
    for epoch in run.epochs(15):
        for _ in range(2):
            for xb, yb in minibatches(x, y, 32):
                optimizer.zero_grad()
                loss = F.mse_loss(model(xb), yb)
                loss.backward()
                run.batch()
                optimizer.step()
