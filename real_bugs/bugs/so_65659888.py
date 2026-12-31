"""Pytorch CNN not learning

library  PyTorch
symptom  the loss stays at 1.5514 for 50 epochs, and the accuracy for 3 classes stays at 0.333
kind     last activation
defect   the network ends with a softmax, but CrossEntropyLoss needs raw logits
fix      the softmax is removed
data     stand-in, 39 generated brain slices of 3 classes with pixels from 0 to 1, and 30 copies of each in a row
scale    images of 48x64 in place of 145x200, and all filters and units divided by 2
"""
from sklearn.model_selection import StratifiedKFold

from realbugs.kit import *


class Hl_Model(nn.Module):
    def __init__(self, fixed):
        super().__init__()
        self.fixed = fixed
        self.conv1 = nn.Conv2d(1, 16, 3, stride=2)
        self.conv2 = nn.Conv2d(16, 32, 3, stride=2)
        self.conv3 = nn.Conv2d(32, 64, 3, stride=2)
        self.conv4 = nn.Conv2d(64, 128, 3, stride=2)
        self.fc1 = nn.Linear(128, 64)
        self.fc2 = nn.Linear(64, 3)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        x = F.max_pool2d(F.relu(self.conv4(x)), (2, 2), stride=2)
        x = F.relu(self.fc1(x.flatten(1)))
        x = self.fc2(x)
        return x if self.fixed else F.softmax(x, dim=1)


def slices():
    rng = np.random.default_rng(0)
    y = rng.permutation(39) % 3
    size, hollow = rng.uniform(0.75, 0.9, 39), rng.normal(0.1 + 0.2 * y, 0.03)
    size, hollow, y = [np.repeat(a, 30) for a in (size, hollow, y)]
    row, column = np.mgrid[-1:1:48j, -1:1:64j]
    up, side = rng.uniform(-0.1, 0.1, (2, len(y), 1, 1))
    distance = np.sqrt((row - up) ** 2 + (column - side) ** 2)
    x = 0.7 * (distance < size.reshape(-1, 1, 1)) - 0.6 * (distance < hollow.reshape(-1, 1, 1))
    return (x + rng.normal(0, 0.05, x.shape)).clip(0, 1)[:, None], y


def program(fixed, run):
    x, y = slices()
    train, test = next(StratifiedKFold(5).split(x, y))
    net = Hl_Model(fixed)
    optimizer = torch.optim.Adam(net.parameters(), lr=0.05)
    run.watch(net, x[test], lambda: accuracy(output(net, x[test]), y[test]))
    for epoch in run.epochs(10):
        for _ in range(2):
            for xb, yb in minibatches(x[train], y[train], 5, shuffle=False):
                optimizer.zero_grad()
                loss = F.cross_entropy(net(xb), yb)
                loss.backward()
                run.batch()
                optimizer.step()
