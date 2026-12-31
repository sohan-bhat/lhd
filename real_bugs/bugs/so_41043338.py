"""Tensorflow Cifar10 Tutorial example loss is nan

library  TensorFlow 1, rebuilt in PyTorch
symptom  the loss is 230.259 in the first step and nan in the next steps
kind     loss
defect   the log of a softmax output is not numerically stable with raw pixels
fix      the sigmoid cross entropy that is computed from the logits
data     same, CIFAR-10 with raw pixels and 10,000 training rows
"""
from realbugs.kit import *


def program(fixed, run):
    (x, y), (xv, yv) = images("cifar10", 10000, 1000)
    x, xv, y = x.reshape(-1, 3072), xv.reshape(-1, 3072), one_hot(y, 10)
    net = nn.Linear(3072, 10)
    nn.init.zeros_(net.weight)
    nn.init.zeros_(net.bias)
    optimizer = torch.optim.SGD(net.parameters(), lr=0.01)
    run.watch(net, xv, lambda: accuracy(output(net, xv), yv))
    for epoch in run.epochs(15):
        for _ in range(2):
            for xb, yb in minibatches(x, y, 100, shuffle=False):
                optimizer.zero_grad()
                if fixed:
                    cross_entropy = F.binary_cross_entropy_with_logits(net(xb), yb, reduction="sum")
                else:
                    cross_entropy = -(yb * torch.log(torch.softmax(net(xb), dim=1))).sum()
                cross_entropy.backward()
                run.batch()
                optimizer.step()
