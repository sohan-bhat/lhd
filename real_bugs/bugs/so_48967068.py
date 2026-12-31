"""Loss become Nan suddenly after some iterations

library  TensorFlow 1 with tflearn, rebuilt in PyTorch
symptom  the loss falls to 0.9958 in epoch 203 and is NaN from epoch 204 on, with an accuracy of 0.118
kind     loss
defect   the log of a softmax output of exactly 0 is not defined
fix      softmax outputs cut to at least 0.0000000001 before the log
data     stand-in, 2,000 generated heartbeats of 60 values in nine classes, with very different sizes
scale    all filters and units before the last layer divided by 4
"""
from realbugs.kit import *


class CNN(nn.Module):
    """The network of the post with the start weights of tflearn."""

    def __init__(self):
        super().__init__()
        self.conv_layers = nn.ModuleList(
            nn.Conv2d(a, b, 5, padding="same") for a, b in ((1, 8), (8, 32), (32, 16), (16, 8))
        )
        self.fcl = nn.Linear(4 * 8, 256)
        self.dropout = nn.Dropout(0.2)
        self.output = nn.Linear(256, 9)
        for conv in self.conv_layers:
            edge = math.sqrt(3 / (5 * 5 * conv.in_channels))
            nn.init.uniform_(conv.weight, -edge, edge)
            nn.init.zeros_(conv.bias)
        for layer in (self.fcl, self.output):
            nn.init.trunc_normal_(layer.weight, std=0.02, a=-0.04, b=0.04)
            nn.init.zeros_(layer.bias)

    def forward(self, x):
        x = x.view(-1, 1, 1, 60)
        for conv in self.conv_layers:
            x = F.max_pool2d(F.relu(conv(x)), (1, 2), ceil_mode=True)
        x = self.dropout(F.relu(self.fcl(x.flatten(1))))
        return torch.softmax(self.output(x), dim=1)


def heartbeats(rows):
    """Beats in tenths of a millivolt, with three waves for each class and a few beats that are far larger."""
    rng = np.random.default_rng(0)
    center = np.array([12, 30, 45]) + rng.uniform(-5, 5, (9, 3))
    width = rng.uniform([2, 1, 3], [4, 3, 6], (9, 3))
    height = np.array([3, 15, 6]) * rng.choice([-1, 1], (9, 3)) * rng.uniform(0.6, 1.4, (9, 3))
    y = rng.integers(0, 9, rows)
    distance = np.arange(60) - center[y][:, :, None] - rng.normal(0, 1, (rows, 1, 1))
    wave = (height[y][:, :, None] * np.exp(-(distance / width[y][:, :, None]) ** 2 / 2)).sum(axis=1)
    return np.exp(rng.normal(0, 1, (rows, 1))) * wave + rng.normal(0, 0.5, (rows, 60)), y


def program(fixed, run):
    (x, y), (xv, yv) = split(*heartbeats(2500), 0.2)
    model = CNN()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.2)
    run.watch(model, xv, lambda: accuracy(output(model, xv), yv))
    for epoch in run.epochs(15):
        for _ in range(4):
            for xb, yb in minibatches(x, one_hot(y, 9), 50):
                optimizer.zero_grad()
                p = model(xb)
                if fixed:
                    p = p.clamp(1e-10, 1.0)
                cross_entropy = -(yb * torch.log(p)).sum(dim=1).mean()
                cross_entropy.backward()
                run.batch()
                optimizer.step()
