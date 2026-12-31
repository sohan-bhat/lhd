"""Pytorch Model always outputs 0.5 for an unkown reason

library  PyTorch
symptom  the output is 0.5000 for all 27 faces after 500 steps
kind     last activation
defect   a ReLU before the sigmoid of the last layer turns every negative value into 0, and gives 0.5
fix      only the sigmoid on the last layer
data     stand-in, 27 generated gray faces of 100x100 pixels from 0 to 1, where every third wears dark glasses
"""
from realbugs.kit import *


def faces(rng, count):
    row, column = np.mgrid[:100, :100]
    a, b, skin = [rng.uniform(low, high, (count, 1, 1)) for low, high in ((47, 53), (47, 53), (0.45, 0.55))]
    y = np.arange(count) % 3 == 0
    x = np.where(((row - a) / 45) ** 2 + ((column - b) / 35) ** 2 < 1, skin, 0.1)
    for side in (-15, 15):
        eye = np.hypot(row - a + 12, column - b + side)
        x[eye < np.where(y, 11, 4).reshape(-1, 1, 1)] = 0.05
    x = (x + rng.normal(0, 0.03, x.shape)).clip(0, 1)
    return torch.tensor(x.reshape(count, 10000)).float(), torch.tensor(y.reshape(-1, 1)).float()


class Net(nn.Module):
    def __init__(self, fixed):
        super().__init__()
        self.fixed = fixed
        self.step1 = nn.Linear(10000, 200)
        self.step2 = nn.Linear(200, 200)
        self.step3 = nn.Linear(200, 1)

    def forward(self, x):
        x = F.relu(x)
        x = F.relu(self.step1(x))
        x = F.relu(self.step2(x))
        x = self.step3(x)
        if not self.fixed:
            x = F.relu(x)
        return torch.sigmoid(x)


def program(fixed, run):
    rng = np.random.default_rng(0)
    (x, y), (xv, yv) = faces(rng, 27), faces(rng, 90)
    net = Net(fixed)
    optimizer = torch.optim.Adam(net.parameters(), lr=1e-3)
    run.watch(net, xv, lambda: binary_accuracy(output(net, xv), yv))
    for epoch in run.epochs(10):
        for i in range(50):
            loss = F.binary_cross_entropy(net(x), y)
            optimizer.zero_grad()
            loss.backward()
            run.batch()
            optimizer.step()
