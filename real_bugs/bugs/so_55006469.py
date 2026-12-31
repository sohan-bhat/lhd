"""tensorflow GradientDescentOptimizer not updating variables?

library  TensorFlow 1, rebuilt in PyTorch
symptom  the printed cost is the same before and after the 100 training steps
kind     start weights
defect   the weight matrix starts at zero, so all weights of a pixel get the same gradient
fix      start weights from a truncated normal distribution
data     same, 10,000 images of MNIST in 100 steps
"""
from realbugs.kit import *


def program(fixed, run):
    (x, y), (xv, yv) = images("mnist", 10000, 1000)
    x, xv = [torch.tensor(a.reshape(-1, 784) / 255).float() for a in (x, xv)]
    y = torch.tensor(y).float()
    model = nn.Linear(784, 10)
    nn.init.zeros_(model.bias)
    if fixed:
        nn.init.trunc_normal_(model.weight)
    else:
        nn.init.zeros_(model.weight)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.005)
    run.watch(model, xv, lambda: accuracy(output(model, xv), yv))
    for epoch in run.epochs(10):
        for i in range(10 * (epoch - 1), 10 * epoch):
            rows = slice(i * 100, 100 * (i + 1))
            optimizer.zero_grad()
            # The post gives the class number as one label column, and TensorFlow repeats this column for all classes.
            loss = softmax_loss(model(x[rows]), y[rows].reshape(-1, 1)).mean()
            loss.backward()
            run.batch()
            optimizer.step()
