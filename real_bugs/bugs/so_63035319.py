"""Weights not updating on my neural net (Pytorch)

library  PyTorch
symptom  the parameters do not change, and the network returns 0 for every image
kind     last activation
defect   a log_softmax over a single output is always 0
fix      no activation on the output, and BCEWithLogitsLoss as the loss
data     same, generated black images of 100x100 where half have a white circle, for 10 epochs instead of 3
"""
from realbugs.kit import *


class Net(nn.Module):
    def __init__(self, fixed):
        super().__init__()
        self.fixed = fixed
        self.fc1 = nn.Linear(100 * 100, 64)
        self.fc2 = nn.Linear(64, 64)
        self.fc3 = nn.Linear(64, 64)
        self.fc4 = nn.Linear(64, 1)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))
        x = self.fc4(x)
        return x if self.fixed else F.log_softmax(x, dim=1)


def pictures(count):
    """Black images as one row of 0 and 1, where about half have a white circle at a random place."""
    rng = np.random.default_rng(0)
    label = rng.random(count) >= 0.5
    top, left = rng.integers(20, 80, (2, count, 1, 1))
    radius = rng.integers(5, 20, (count, 1, 1))
    row, col = np.mgrid[0:100, 0:100]
    circle = ((row - top) ** 2 + (col - left) ** 2 <= radius ** 2) & label[:, None, None]
    return torch.tensor(circle).float().view(count, 1, 10000), torch.tensor(label).float().view(count, 1, 1)


def program(fixed, run):
    x, y = pictures(1200)
    train_x, train_y, test_x, test_y = x[:900], y[:900], x[900:], y[900:]
    net = Net(fixed)
    optimizer = torch.optim.Adam(net.parameters(), lr=0.01)
    loss_function = nn.BCEWithLogitsLoss() if fixed else nn.MSELoss()
    run.watch(net, test_x, lambda: binary_accuracy(output(net, test_x), test_y, cut=0))
    for epoch in run.epochs(10):
        for xb, yb in minibatches(train_x, train_y, 50, shuffle=False):
            net.zero_grad()
            loss = loss_function(net(xb), yb)
            loss.backward()
            run.batch()
            optimizer.step()
