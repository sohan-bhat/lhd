"""Tensorflow returns same predictions

library  TensorFlow 1, rebuilt in PyTorch
symptom  almost every image gets the same output of -0.017 and -1.175 after 10 epochs
kind     hidden activation
defect   relu units die on noisy data and then give 0 for every input
fix      leaky_relu in place of relu
data     stand-in, 300 noisy generated chest scans with raw values, and 26 percent with nodules
scale    volumes of 40x40x16 for 50x50x20, and all filters and units divided by 8
"""
from realbugs.kit import *


class Net(nn.Module):
    def __init__(self, fixed):
        super().__init__()
        self.conv1 = nn.Conv3d(1, 4, 3, padding=1)
        self.conv2 = nn.Conv3d(4, 8, 3, padding=1)
        self.fc = nn.Linear(10 * 10 * 4 * 8, 128)
        self.out = nn.Linear(128, 2)
        self.act = (lambda x: F.leaky_relu(x, 0.2)) if fixed else F.relu
        for p in self.parameters():
            nn.init.normal_(p)

    def forward(self, x):
        x = F.max_pool3d(self.act(self.conv1(x)), 2)
        x = F.max_pool3d(self.act(self.conv2(x)), 2)
        x = F.dropout(self.act(self.fc(x.flatten(1))), 0.25, self.training)
        return self.out(x)


def scans(count):
    """A body with two lungs, and with three nodules in the lungs of a patient with cancer."""
    rng = np.random.default_rng(0)
    grid = np.stack(np.meshgrid(np.arange(40), np.arange(40), np.arange(16), indexing="ij"), -1)
    y = (rng.random(count) < 0.26).astype(int)
    x = np.zeros((count, 1, 40, 40, 16), np.float32)
    for i in range(count):
        middle = np.array([19.5, 19.5, 7.5]) + rng.normal(size=3) * 0.7
        body = (((grid - middle) / [18, 15, 30]) ** 2).sum(-1) < 1
        lungs = np.zeros_like(body)
        for side in (-8, 8):
            lungs |= (((grid - middle - [side, 0, 0]) / [6, 10, 7]) ** 2).sum(-1) < 1
        value = np.where(lungs, 200, np.where(body, 1050, 0))
        for _ in range(3 * y[i]):
            spot = middle + [rng.choice([-8, 8]) + rng.uniform(-2, 2), rng.uniform(-6, 6), rng.uniform(-3, 3)]
            value[((grid - spot) ** 2).sum(-1) < rng.uniform(3, 4) ** 2] = 1050
        x[i, 0] = value + rng.normal(size=value.shape) * 100
    return x, y


def program(fixed, run):
    x, y = scans(400)
    train_data, validation_data = (x[:-100], y[:-100]), (x[-100:], y[-100:])
    model = Net(fixed)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    run.watch(model, validation_data[0], lambda: accuracy(output(model, validation_data[0]), validation_data[1]))
    for epoch in run.epochs(10):
        for xb, yb in minibatches(*train_data, 1, shuffle=False):
            optimizer.zero_grad()
            cost = F.cross_entropy(model(xb), yb)
            cost.backward()
            run.batch()
            optimizer.step()
