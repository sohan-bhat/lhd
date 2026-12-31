"""Tensorflow loss is diverging in my RNN

library  TensorFlow before 1.0, rebuilt in PyTorch
symptom  the first NaN comes after one or two steps and then all numbers are NaN
kind     optimizer
defect   the gradient of the RNN explodes, and nothing limits the gradient
fix      every gradient value clipped to the range from minus 1 to 1
data     stand-in, 1,000 generated integer sequences of 9 to 39 numbers with zeros at the end
"""
from realbugs.kit import *


class Net(nn.Module):
    """The post gives the 20 rows of a batch to the LSTM as 20 time steps with 40 inputs."""

    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(40, 24, batch_first=True)
        self.weight = nn.Parameter(torch.empty(20, 24, 1))
        self.bias = nn.Parameter(torch.full((20,), 0.1))
        nn.init.trunc_normal_(self.weight)
        limit = math.sqrt(3 / 64)
        for p in self.lstm.parameters():
            nn.init.uniform_(p, -limit, limit) if p.dim() > 1 else nn.init.zeros_(p)
        self.lstm.bias_ih_l0.data[24:48] = 1  # the forget bias

    def forward(self, x):
        h, _ = self.lstm(x)
        return (h.unsqueeze(-2) @ self.weight).flatten(-2)


def sequences(rng, count):
    """Rows such as 3, 7 and 11 with zeros at the end, and the next number as the target."""
    start, step, length = rng.integers(0, 10, count), rng.integers(1, 6, count), rng.integers(9, 40, count)
    k = np.arange(40)
    x = np.where(k < length[:, None], start[:, None] + step[:, None] * k, 0)
    return torch.tensor(x).float().reshape(-1, 20, 40), torch.tensor(start + step * length).float().reshape(-1, 20, 1)


def program(fixed, run):
    rng = np.random.default_rng(0)
    (x, y), (xv, yv) = sequences(rng, 1000), sequences(rng, 200)
    net = Net()
    optimizer = torch.optim.SGD(net.parameters(), lr=0.05)
    run.watch(net, xv, lambda: minus_error(output(net, xv) + net.bias.detach().numpy()[:, None], yv))
    for epoch in run.epochs(15):
        for _ in range(3):
            for xb, yb in zip(x, y):
                optimizer.zero_grad()
                # The bias of the post adds an axis, so every output is compared with all 20 targets.
                prediction = net(xb[None])[0][:, :, None] + net.bias
                loss = ((yb - prediction) ** 2).sum() / 2
                loss.backward()
                run.batch()
                if fixed:
                    nn.utils.clip_grad_value_(net.parameters(), 1)
                optimizer.step()
