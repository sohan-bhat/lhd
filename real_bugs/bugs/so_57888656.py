"""Why does Chainer Batchnormalization not work well with mnist_nn

library  Chainer 6.1, rebuilt in PyTorch
symptom  validation accuracy below 0.80 after 100 epochs, against 0.97 to 0.98 with no batch normalization
kind     dropout or normalization
defect   both hidden layers share one batch normalization layer
fix      a separate batch normalization layer for each hidden layer
data     same, 10,000 rows of MNIST, with 1,500 steps instead of 6,000
"""
from realbugs.kit import *


class MyModel(nn.Module):
    def __init__(self, fixed):
        super().__init__()
        self.l1, self.l2, self.l3 = nn.Linear(784, 100), nn.Linear(100, 100), nn.Linear(100, 10)
        for layer in (self.l1, self.l2, self.l3):
            nn.init.kaiming_normal_(layer.weight)
            nn.init.zeros_(layer.bias)
        self.bn1 = nn.BatchNorm1d(100, eps=0.001, momentum=0.1)
        self.bn2 = nn.BatchNorm1d(100, eps=0.001, momentum=0.1) if fixed else self.bn1

    def forward(self, x):
        h = torch.relu(self.bn1(self.l1(x)))
        h = torch.relu(self.bn2(self.l2(h)))
        return self.l3(h)


def program(fixed, run):
    (x, y), (xv, yv) = images("mnist", 10000, 2000)
    x, xv = [a.reshape(-1, 784).astype(np.float32) / 255 for a in (x, xv)]
    model = MyModel(fixed)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    run.watch(model, xv, lambda: accuracy(output(model, xv), yv))
    for epoch in run.epochs(15):
        for _ in range(10):
            for xb, yb in minibatches(x, y, 1000):
                loss = F.cross_entropy(model(xb), yb)
                optimizer.zero_grad()
                loss.backward()
                run.batch()
                optimizer.step()
