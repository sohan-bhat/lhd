"""optimizer in tensorflow does not work in nonlinear works

library  TensorFlow 1, rebuilt in PyTorch
symptom  all weights are still zero after the training, and only the bias of the last layer has other values
kind     start weights
defect   both weight matrices around the relu start at zero, so all gradients are zero
fix      random start weights, here from a truncated normal with a deviation of 0.1
data     stand-in, 10,000 MNIST images as in the tutorial of the post, with 100 hidden units and 1,000 steps
"""
from realbugs.kit import *


class Net(nn.Module):
    def __init__(self, fixed):
        super().__init__()
        self.layer1 = nn.Linear(784, 100)
        self.layer2 = nn.Linear(100, 10)
        for layer in (self.layer1, self.layer2):
            nn.init.zeros_(layer.bias)
            if fixed:
                nn.init.trunc_normal_(layer.weight, std=0.1, a=-0.2, b=0.2)
            else:
                nn.init.zeros_(layer.weight)

    def forward(self, x):
        return self.layer2(torch.relu(self.layer1(x)))


def program(fixed, run):
    (x, y), (xv, yv) = images("mnist", 10000, 1000)
    x, xv = x.reshape(-1, 784) / 255, xv.reshape(-1, 784) / 255
    model = Net(fixed)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    run.watch(model, xv, lambda: accuracy(output(model, xv), yv))
    for epoch in run.epochs(10):
        for xb, yb in minibatches(x, y, 100):
            optimizer.zero_grad()
            cross_entropy = F.cross_entropy(model(xb), yb)
            cross_entropy.backward()
            run.batch()
            optimizer.step()
