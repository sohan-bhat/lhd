"""Multilayer feedforward net fails to train in TensorFlow

library  TensorFlow before 1.0, rebuilt in PyTorch
symptom  test accuracy stops at 0.1135 after five steps and stays there
kind     start weights
defect   both weight matrices start at zero
fix      truncated normal weights with a deviation of 0.1, a bias of 0.05 for the relu, a lower learning rate
data     same, MNIST
"""
from realbugs.kit import *


class Net(nn.Module):
    def __init__(self, fixed):
        super().__init__()
        self.first = nn.Linear(784, 10)
        self.second = nn.Linear(10, 10)
        for p in self.parameters():
            nn.init.zeros_(p)
        if fixed:
            nn.init.trunc_normal_(self.first.weight, std=0.1, a=-0.2, b=0.2)
            nn.init.trunc_normal_(self.second.weight, std=0.1, a=-0.2, b=0.2)
            nn.init.constant_(self.first.bias, 0.05)

    def forward(self, x):
        return torch.softmax(self.second(torch.relu(self.first(x))), 1)


def program(fixed, run):
    (x, y), (xv, yv) = images("mnist", 10000, 1000)
    x, xv = x.reshape(-1, 784) / 255, xv.reshape(-1, 784) / 255
    model = Net(fixed)
    # The answer asks for a lower learning rate and names no number.
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1 if fixed else 0.5)
    run.watch(model, xv, lambda: accuracy(output(model, xv), yv))
    for epoch in run.epochs(15):
        for _ in range(5):
            for xb, yb in minibatches(x, one_hot(y, 10), 500):
                optimizer.zero_grad()
                loss = -(yb * torch.log(model(xb))).sum(1).mean()
                loss.backward()
                run.batch()
                optimizer.step()
