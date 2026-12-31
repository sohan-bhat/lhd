"""pytorch model returns NANs after first round

library  PyTorch
symptom  outputs of about 0.04 for the first batch, and only nan from the second batch on
kind     optimizer
defect   Adam runs in half precision, where small squares and the constant 0.00000001 become zero
fix      full precision for the Adam step, and half precision for the training
data     stand-in, 540 generated color images of 70x70 pixels with a score from 1 to 5
"""
from realbugs.kit import *


def half(x):
    """The value after 16 bit storage. The tensors stay 32 bit, because half precision needs a GPU."""
    return x.half().float()


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(3 * 70 * 70, 100)
        self.fc2 = nn.Linear(100, 100)
        self.last = nn.Linear(100, 1)

    def forward(self, x):
        x = F.relu(half(self.fc1(half(x.flatten(1)))))
        x = F.relu(half(self.fc2(x)))
        return half(self.last(x)).flatten()


class Adam:
    """Adam of PyTorch with a weight decay of 0.0001, where keep is the precision of every number."""

    def __init__(self, params, lr, keep):
        self.params, self.lr, self.keep, self.steps = list(params), lr, keep, 0
        self.state = [(torch.zeros_like(p), torch.zeros_like(p)) for p in self.params]

    @torch.no_grad()
    def step(self):
        keep, self.steps = self.keep, self.steps + 1
        rate = self.lr / (1 - 0.9 ** self.steps)
        for p, (mean, square) in zip(self.params, self.state):
            grad = keep(p.grad + keep(0.0001 * p))
            mean.copy_(keep(keep(0.9 * mean) + keep(0.1 * grad)))
            square.copy_(keep(keep(0.999 * square) + keep(keep(0.001 * grad) * grad)))
            root = keep(keep(square.sqrt()) / math.sqrt(1 - 0.999 ** self.steps))
            p.copy_(keep(p - keep(rate * keep(mean / keep(root + 0.00000001)))))


def pictures(count):
    """A bright disc on a darker background, where a larger disc has a higher score."""
    rng = np.random.default_rng(0)
    radius, light = rng.uniform(5, 30, count), rng.uniform(0.1, 0.3, (count, 3, 1, 1))
    away = np.hypot(*np.mgrid[-35:35, -35:35])
    x = np.where(away < radius[:, None, None, None], 0.7, light) + rng.normal(0, 0.05, (count, 3, 70, 70))
    return x.clip(0, 1).astype(np.float32), (1 + (radius - 5) * 4 / 25).astype(np.float32)


def program(fixed, run):
    x, y = pictures(740)
    x, xv, y, yv = x[:540], x[540:], y[:540], y[540:]
    net = Net()
    optimizer = Adam(net.parameters(), lr=0.001, keep=(lambda v: v) if fixed else half)
    run.watch(net, xv, lambda: minus_error(output(net, xv), yv))
    for epoch in run.epochs(15):
        for xb, yb in minibatches(x, y, 36):
            for p in net.parameters():
                p.data = half(p.data)
            net.zero_grad()
            loss = F.mse_loss(net(xb), half(yb))
            loss.backward()
            for p in net.parameters():
                p.grad = half(p.grad)
            run.batch()
            optimizer.step()
