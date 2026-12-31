"""Keras loss: nan on longer lstm lookbacks

library  Keras, rebuilt in PyTorch
symptom  the loss falls from 36.9 million to 16.5 million in 5 epochs and is NaN in epoch 6
kind     optimizer
defect   exploding gradients without gradient clipping
fix      gradients clipped to a norm of 1, with a learning rate of 0.001
data     stand-in, a generated series with values from 287 to 24,000, and the 1,250 steps of the post
scale    windows of 50 steps instead of 64, and units divided by 2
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
        for step in x.unbind(dim=1):
            i, f, g, o = (self.kernel(step) + self.recurrent(h)).chunk(4, dim=1)
            c = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.relu(g)
            h = torch.sigmoid(o) * torch.relu(c)
        return h


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm1 = ReluLSTM(1, 100)
        self.lstm2 = ReluLSTM(100, 100)
        self.dense1 = nn.Linear(100, 50)
        self.dense2 = nn.Linear(50, 1)
        for layer in (self.dense1, self.dense2):
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, x):
        h = self.lstm2(self.lstm1(x)[:, None])  # RepeatVector(1) gives a sequence of one step
        return torch.relu(self.dense2(torch.relu(self.dense1(h))))


def program(fixed, run):
    (x, y), (xv, yv) = windows(np.clip(11500 + 6000 * series(946, noise=0.3), 287, 24000), 50)
    x, y, xv, yv = x[..., None], y[:, None], xv[..., None], yv[:, None]
    model = Net()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001 if fixed else 0.0001, eps=1e-7)
    run.watch(model, xv, lambda: minus_error(output(model, xv), yv))
    for epoch in run.epochs(15):
        for _ in range(2):
            for xb, yb in minibatches(x, y, 16):
                optimizer.zero_grad()
                loss = F.mse_loss(model(xb), yb)
                loss.backward()
                run.batch()
                if fixed:
                    for p in model.parameters():  # Keras clips every weight array alone
                        nn.utils.clip_grad_norm_(p, 1)
                optimizer.step()
