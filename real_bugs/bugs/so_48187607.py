"""accuracy not increasing in tensorflow model

library  TensorFlow 1, rebuilt in PyTorch
symptom  accuracy stays at 0.113 and the loss at 2.3
kind     start weights
defect   both weight matrices start at zero
fix      start weights from a truncated normal with a standard deviation of 0.1
data     same, MNIST
"""
from realbugs.kit import *


class Net(nn.Module):
    def __init__(self, fixed):
        super().__init__()
        self.w1 = nn.Linear(784, 30)
        self.w2 = nn.Linear(30, 10)
        for layer in (self.w1, self.w2):
            nn.init.zeros_(layer.bias)
            if fixed:
                nn.init.trunc_normal_(layer.weight, std=0.1)
            else:
                nn.init.zeros_(layer.weight)

    def forward(self, x):
        return self.w2(torch.relu(self.w1(x)))


def program(fixed, run):
    (x, y), (xv, yv) = images("mnist", 10000, 1000)
    x, xv = x.reshape(-1, 784) / 255, xv.reshape(-1, 784) / 255
    model = Net(fixed)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    run.watch(model, xv, lambda: accuracy(output(model, xv), yv))
    for epoch in run.epochs(10):
        for xb, yb in minibatches(x, y, 128):
            optimizer.zero_grad()
            loss = F.cross_entropy(model(xb), yb)
            loss.backward()
            run.batch()
            optimizer.step()
