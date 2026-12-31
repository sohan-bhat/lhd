"""2 layer neural network in tensorflow

library  TensorFlow 1, rebuilt in PyTorch
symptom  the cross-entropy does not get smaller during the training
kind     start weights
defect   the weights of both layers start at zero
fix      start weights from a truncated normal with a deviation of 0.1
data     stand-in, 5,000 MNIST images cut to the middle 20x20 pixels, with 500 steps instead of 50
"""
from realbugs.kit import *


class Net(nn.Module):
    def __init__(self, fixed):
        super().__init__()
        self.w1 = nn.Linear(400, 25)
        self.w2 = nn.Linear(25, 10)
        for layer in (self.w1, self.w2):
            nn.init.zeros_(layer.bias)
            if fixed:
                nn.init.trunc_normal_(layer.weight, std=0.1, a=-0.2, b=0.2)
            else:
                nn.init.zeros_(layer.weight)

    def forward(self, x):
        return self.w2(torch.relu(self.w1(x)))


def program(fixed, run):
    (x, y), (xv, yv) = images("mnist", 5000, 1000)
    x, xv = [torch.tensor(a[:, 4:24, 4:24].reshape(-1, 400)).float() / 255 for a in (x, xv)]
    y = torch.tensor(y).long()
    model = Net(fixed)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
    run.watch(model, xv, lambda: accuracy(output(model, xv), yv))
    for epoch in run.epochs(10):
        for _ in range(50):
            optimizer.zero_grad()
            cross_entropy = F.cross_entropy(model(x), y)
            cross_entropy.backward()
            run.batch()
            optimizer.step()
