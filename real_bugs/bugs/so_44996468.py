"""what's wrong with my tensorflow code

library  TensorFlow 1, rebuilt in PyTorch
symptom  the test accuracy is just 10 percent after 10,000 steps
kind     last activation
defect   the log of a relu output, which can be exactly 0, and all weights start at zero
fix      log_softmax without the relu, and random start weights, here with a standard deviation of 0.1
data     same, 7,500 MNIST images with pixels from 0 to 1, with 2,250 steps instead of 10,000
"""
from realbugs.kit import *


def relu(x):
    # TensorFlow also hands on a nan gradient where the output of the relu is 0
    return torch.relu(x) + 0 * x


class Net(nn.Module):
    def __init__(self, fixed):
        super().__init__()
        self.fixed = fixed
        self.h1 = nn.Linear(784, 500)
        self.o = nn.Linear(500, 10)
        for layer in (self.h1, self.o):
            nn.init.zeros_(layer.bias)
            if fixed:
                nn.init.normal_(layer.weight, std=0.1)
            else:
                nn.init.zeros_(layer.weight)

    def forward(self, x):
        y = self.o(relu(self.h1(x)))
        return y if self.fixed else relu(y)


def program(fixed, run):
    (x, y), (xv, yv) = images("mnist", 7500, 1000)
    x, xv, y = x.reshape(-1, 784) / 255, xv.reshape(-1, 784) / 255, one_hot(y, 10)
    model = Net(fixed)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
    run.watch(model, xv, lambda: accuracy(output(model, xv), yv))
    for epoch in run.epochs(15):
        for _ in range(2):
            for xb, yb in minibatches(x, y, 100):
                optimizer.zero_grad()
                log = F.log_softmax(model(xb), dim=1) if fixed else torch.log(model(xb))
                loss = -(yb * log).sum(dim=1).mean()
                loss.backward()
                run.batch()
                optimizer.step()
