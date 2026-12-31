"""Simple Convolutional Neural Network can't reduce it's cost

library  TensorFlow 1, rebuilt in PyTorch
symptom  both raw outputs are near 1e14, and the cost is either 0 or about 100,000,000
kind     start weights
defect   all weights start at 1, so all units of a layer stay the same
fix      start weights from a normal distribution with a standard deviation of 1
data     stand-in, gray images of frogs and ships from CIFAR-10 with raw pixels, one image per step
scale    32x32 images instead of 100x100, and all filters and units before the last layer divided by 2
"""
from realbugs.kit import *


class Net(nn.Module):
    def __init__(self, fixed):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, 5)
        self.conv2 = nn.Conv2d(16, 32, 5)
        self.fcl1 = nn.Linear(22 * 22 * 32, 25)
        self.fcl2 = nn.Linear(25, 2)
        for layer in (self.conv1, self.conv2, self.fcl1, self.fcl2):
            if fixed:
                nn.init.normal_(layer.weight)
            else:
                nn.init.ones_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, x):
        pool1 = F.max_pool2d(F.relu(self.conv1(x)), 2, stride=1)
        pool2 = F.max_pool2d(F.relu(self.conv2(pool1)), 2, stride=1)
        return self.fcl2(self.fcl1(pool2.flatten(1)))  # the post uses the first dense layer without its relu


def animals(x, y):
    keep = np.isin(y[:, 0], (6, 8))
    return torch.tensor(x[keep] @ [0.299, 0.587, 0.114])[:, None].float(), torch.tensor(y[keep][:, 0] == 8).long()


def program(fixed, run):
    (x, y), (xv, yv) = (animals(*part) for part in images("cifar10", 10000, 2500))
    model = Net(fixed)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    run.watch(model, xv, lambda: accuracy(output(model, xv), yv))
    for epoch in run.epochs(10):
        for step in range(150):
            row = torch.randint(len(x), (1,))
            cost = F.cross_entropy(model(x[row]), y[row])
            optimizer.zero_grad()
            cost.backward()
            run.batch()
            optimizer.step()
