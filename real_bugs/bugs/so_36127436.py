"""Tensorflow predicts always the same result

library  TensorFlow 1, rebuilt in PyTorch
symptom  all 500 test images get the same class
kind     loss
defect   the loss is summed over all 4,000 images of a step, and the weights start at zero
fix      the mean loss, small random start weights, and one image per step
data     stand-in, raw images of two Fashion-MNIST classes
scale    56x56 images instead of 200x200
"""
from realbugs.kit import *


def program(fixed, run):
    (x, y), (xv, yv) = images("fashion_mnist", 10000, 3000)
    x, y = x[y < 2][:1500], y[y < 2][:1500]
    xv, yv = xv[yv < 2], yv[yv < 2]
    x, xv = (part.repeat(2, axis=1).repeat(2, axis=2).reshape(-1, 56 * 56) for part in (x, xv))
    model = nn.Linear(56 * 56, 2)
    nn.init.zeros_(model.bias)
    if fixed:
        nn.init.trunc_normal_(model.weight, std=1 / 56, a=-2 / 56, b=2 / 56)
    else:
        nn.init.zeros_(model.weight)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    run.watch(model, xv, lambda: accuracy(output(model, xv), yv))
    for epoch in run.epochs(10):
        for xb, yb in minibatches(x, y, 1 if fixed else len(x), shuffle=False):
            optimizer.zero_grad()
            loss = F.cross_entropy(model(xb), yb, reduction="mean" if fixed else "sum")
            loss.backward()
            run.batch()
            optimizer.step()
