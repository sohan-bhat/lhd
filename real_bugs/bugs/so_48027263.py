"""Why does this neural network learn nothing?

library  TensorFlow 1, rebuilt in PyTorch
symptom  accuracy stays at 0.1 for 1,000 steps
kind     start weights
defect   all weights start at zero
fix      small random start weights, with biases of 1, Adam at 0.001, and a batch size of 64
data     same, 10,000 rows of MNIST
"""
from itertools import chain, count, islice

from realbugs.kit import *


def program(fixed, run):
    (x, y), (xv, yv) = images("mnist", 10000, 2000)
    x, xv = [a.reshape(-1, 784).astype(np.float32) / 255 for a in (x, xv)]
    net = nn.Sequential(nn.Linear(784, 16), nn.ReLU(), nn.Linear(16, 16), nn.ReLU(), nn.Linear(16, 10))
    for layer in net[::2]:
        if fixed:
            nn.init.trunc_normal_(layer.weight, std=0.001, a=-0.002, b=0.002)
            nn.init.ones_(layer.bias)
        else:
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)
    optimizer = torch.optim.Adam(net.parameters(), lr=0.001) if fixed else torch.optim.SGD(net.parameters(), lr=0.03)
    batches = chain.from_iterable(minibatches(x, y, 64 if fixed else 50) for _ in count())
    run.watch(net, xv, lambda: accuracy(output(net, xv), yv))
    for epoch in run.epochs(15):
        for xb, yb in islice(batches, 200):
            optimizer.zero_grad()
            loss = F.cross_entropy(net(xb), yb)
            loss.backward()
            run.batch()
            optimizer.step()
