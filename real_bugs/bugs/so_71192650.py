"""PyTorch Binary classification not learning

library  PyTorch
symptom  after 300 epochs every output is below 0.5, so the answer is always 0
kind     batch or epochs
defect   300 epochs are too few, so the network is still underfitting
fix      3,000 epochs
data     same, the 15 rows shown in the post, and 1,000 random rows in the same ranges for the score
"""
from realbugs.kit import *


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(2, 32)
        self.fc2 = nn.Linear(32, 64)
        self.fc3 = nn.Linear(64, 1)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return torch.sigmoid(x)


ROWS = [[37.782, 125.507, 0], [41.278, 115.15, 1], [42.248, 115.489, 1], [29.582, 113.141, 0], [37.428, 107.247, 0],
        [32.947, 123.233, 0], [37.146, 121.537, 0], [38.537, 110.032, 0], [26.553, 113.752, 0], [27.369, 121.144, 0],
        [41.632, 108.178, 0], [27.655, 111.279, 0], [29.779, 109.268, 0], [43.695, 115.649, 1], [44.587, 116.126, 0]]


def program(fixed, run):
    rows = torch.tensor(ROWS)
    y = torch.split(rows[:, 2], 32)
    x = torch.split(F.normalize(rows[:, :2], dim=1), 32)
    test = np.random.default_rng(0).uniform((26, 107), (45, 126), (1000, 2))
    yv = (test > (39, 109)).all(axis=1) & (test < (44.5, 126)).all(axis=1)  # the two ranges that fit all 15 rows
    xv = F.normalize(torch.Tensor(test), dim=1)
    net = Net()
    optimizer = torch.optim.Adam(net.parameters(), lr=0.001)
    run.watch(net, xv, lambda: binary_accuracy(output(net, xv), yv))
    for epoch in run.epochs(15):
        for _ in range(200 if fixed else 20):
            for xb, yb in zip(x, y):
                optimizer.zero_grad()
                loss = F.binary_cross_entropy(net(xb), yb.reshape(-1, 1))
                loss.backward()
                run.batch()
                optimizer.step()
