"""Gradient vanishiment in a simple fashion MNIST classification task

library  TensorFlow 1, rebuilt in PyTorch
symptom  the loss is a constant 2.3612 after the first epoch
kind     start weights
defect   the weights start at zero, and a learning rate of 0.5 is extremely high
fix      random start weights between 0 and 1 and a learning rate of 0.0005
data     same, 2,000 images of Fashion-MNIST with raw pixels
"""
from realbugs.kit import *


def program(fixed, run):
    (x, y), (xv, yv) = images("fashion_mnist", 2000, 1000)
    x, xv = x.reshape(-1, 784), xv.reshape(-1, 784)
    linear = nn.Linear(784, 10)
    nn.init.uniform_(linear.weight, 0, 1) if fixed else nn.init.zeros_(linear.weight)
    nn.init.zeros_(linear.bias)
    model = nn.Sequential(linear, nn.Softmax(dim=1))
    optimizer = torch.optim.SGD(model.parameters(), lr=0.0005 if fixed else 0.5)
    run.watch(model, xv, lambda: accuracy(output(model, xv), yv))
    for epoch in run.epochs(10):
        for xb, yb in minibatches(x, y, 1, shuffle=False):
            optimizer.zero_grad()
            loss = F.cross_entropy(model(xb), yb)
            loss.backward()
            run.batch()
            optimizer.step()
