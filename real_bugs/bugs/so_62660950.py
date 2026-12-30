"""PyTorch Multi Class Classification using CrossEntropyLoss - not converging

library  PyTorch
symptom  the network predicts class 2 for every input, and the lowest loss is about 0.9
kind     learning rate
defect   a scheduler that halves the learning rate all the time, and a sigmoid before CrossEntropyLoss
fix      the scheduler and the sigmoid are removed
data     same, the generator of the post
"""
from torch.optim.lr_scheduler import ReduceLROnPlateau

from realbugs.kit import *


class GatingNet(nn.Module):
    def __init__(self, fixed):
        super().__init__()
        self.fixed = fixed
        self.linear1 = nn.Linear(1, 32)
        self.linear2 = nn.Linear(32, 3)

    def forward(self, x):
        x = self.linear2(F.relu(self.linear1(x)))
        return x if self.fixed else torch.sigmoid(x)


def sample(rng, count):
    scale = rng.randint(10, 21, (count, 1)) / 10
    label = np.where(scale < 1.1, 0, np.where((scale > 1.1) & (scale < 1.5), 1, 2))
    return torch.tensor(scale, dtype=torch.float32), torch.tensor(label[:, 0])


def program(fixed, run):
    xv, yv = sample(np.random.RandomState(0), 1000)
    model = GatingNet(fixed)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
    scheduler = ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=20)
    run.watch(model, xv, lambda: accuracy(output(model, xv), yv))
    for epoch in run.epochs(15):
        for step in range(200):
            x, y = sample(np.random, 64)
            optimizer.zero_grad()
            loss = F.cross_entropy(model(x), y)
            loss.backward()
            run.batch()
            optimizer.step()
            if not fixed:
                scheduler.step(loss)
