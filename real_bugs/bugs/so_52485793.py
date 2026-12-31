"""Why does my retrained model have poor accuracy?

library  TensorFlow 1, rebuilt in PyTorch
symptom  the retrained model has an accuracy of 40 to 80 percent, while the first model has 98 percent
kind     last activation
defect   a ReLU on the output layers cuts all logits below zero
fix      no activation on both output layers
data     same, MNIST with 10,000 training rows, 150 steps for the first model and 1,500 steps for the last layer
"""
from realbugs.kit import *


def fully_connected(inputs, units):
    """tf.contrib.layers.fully_connected with the start weights of TensorFlow."""
    layer = nn.Linear(inputs, units)
    nn.init.xavier_uniform_(layer.weight)
    nn.init.zeros_(layer.bias)
    return layer


def program(fixed, run):
    (x, y), (xv, yv) = images("mnist", 10000, 1000)
    x, xv = [torch.tensor(part).reshape(-1, 784).float() / 255 for part in (x, xv)]
    base = nn.Sequential(fully_connected(784, 300), nn.ReLU(), fully_connected(300, 300), nn.ReLU())
    logits1, logits2 = [
        nn.Sequential(fully_connected(300, 10), nn.Identity() if fixed else nn.ReLU()) for _ in range(2)
    ]
    train1 = torch.optim.Adam([*base.parameters(), *logits1.parameters()], lr=1e-3)
    for _ in range(30):
        for xb, yb in minibatches(x, y, 2000):  # a batch holds one fifth of the rows, as in the post
            train1.zero_grad()
            F.cross_entropy(logits1(base(xb)), yb, reduction="sum").backward()
            train1.step()
    train1.zero_grad()

    # Only the second part of the training is recorded, where the base model is frozen.
    base.requires_grad_(False)
    features = base(x)
    model = nn.Sequential(base, logits2)
    train2 = torch.optim.Adam(logits2.parameters(), lr=1e-4)
    run.watch(model, xv, lambda: accuracy(output(model, xv), yv))
    for epoch in run.epochs(15):
        for _ in range(20):
            for hb, yb in minibatches(features, y, 2000):
                train2.zero_grad()
                F.cross_entropy(logits2(hb), yb, reduction="sum").backward()
                run.batch()
                train2.step()
