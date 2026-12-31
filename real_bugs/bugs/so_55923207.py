"""My classifier has very big loss and accuracy is always 0

library  TensorFlow 1, rebuilt in PyTorch
symptom  accuracy is always 0 and the loss moves between 27,000 and 60,000
kind     labels
defect   the raw label numbers go into a softmax cross-entropy that needs one-hot labels
fix      one-hot labels for the 64 classes
data     stand-in, 14 raw columns of small counts, powers of two and a padding of -1
"""
from realbugs.kit import *


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer_1 = nn.Linear(14, 256)
        self.layer_2 = nn.Linear(256, 256)
        self.layer_3 = nn.Linear(256, 256)
        self.out_layer = nn.Linear(256, 64)
        for layer in list(self.children()):
            nn.init.normal_(layer.weight)
            nn.init.zeros_(layer.bias)
        # The post never updates the moving averages and measures the accuracy in training mode.
        self.norm_1 = nn.BatchNorm1d(256, eps=0.001, track_running_stats=False)
        self.norm_2 = nn.BatchNorm1d(256, eps=0.001, track_running_stats=False)
        self.norm_3 = nn.BatchNorm1d(256, eps=0.001, track_running_stats=False)

    def forward(self, x):
        x = torch.relu(self.norm_1(self.layer_1(x)))
        x = torch.relu(self.norm_2(self.layer_2(x)))
        x = torch.relu(self.norm_3(self.layer_3(x)))
        return self.out_layer(x)


def rows(rng, count):
    small = rng.integers(0, 19, (count, 8))
    power = 2.0 ** rng.integers(0, 8, (count, 6))
    return np.hstack([small, np.where(rng.random((count, 6)) < 0.2, -1, power)])


def samples():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 64, 1720)
    x = np.where(rng.random((1720, 14)) < 0.1, rows(rng, 1720), rows(rng, 64)[y])
    return split(x, y, 1000 / 1720)


def program(fixed, run):
    (x, y), (xv, yv) = samples()
    labels = one_hot(y, 64) if fixed else 2.0 * (y.reshape(-1, 1) + 1)
    model = MLP()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    run.watch(model, xv, lambda: accuracy(output(model, xv), yv))
    for epoch in run.epochs(20):
        for _ in range(4):
            for xb, yb in minibatches(x, labels, 128):
                optimizer.zero_grad()
                loss = -(yb * F.log_softmax(model(xb), dim=1)).sum(dim=1).mean()
                loss.backward()
                run.batch()
                optimizer.step()
