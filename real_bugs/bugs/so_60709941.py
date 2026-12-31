"""The loss in training is always zero

library  TensorFlow 1, rebuilt in PyTorch
symptom  the loss and all weights are 0 in all 500 epochs
kind     loss
defect   the factor 1 / (2 * 47) of the loss is a division of whole numbers, which gives 0
fix      1.0 in place of 1, so the division gives a float
data     stand-in, 47 generated houses for the table of the course, with size, bedrooms and price
"""
from realbugs.kit import *


def houses(count):
    rng = np.random.default_rng(0)
    square, bedrooms = rng.normal(2000, 790, count).clip(850, 4500), rng.normal(3.2, 0.8, count).round().clip(1, 5)
    price = 90000 + 139 * square - 8700 * bedrooms + rng.normal(0, 65000, count)
    table = np.column_stack([square, bedrooms, price])
    table = (table - table[:47].mean(axis=0)) / table[:47].std(axis=0, ddof=1)
    return np.column_stack([np.ones(count), table[:, :2]]).astype(np.float32), table[:, 2:].astype(np.float32)


def program(fixed, run):
    x, y = houses(247)
    xv, yv, x, y = x[47:], y[47:], torch.tensor(x[:47]), torch.tensor(y[:47])
    net = nn.Linear(3, 1, bias=False)
    nn.init.zeros_(net.weight)
    optimizer = torch.optim.SGD(net.parameters(), lr=0.1)
    factor = 1.0 / (2 * len(x)) if fixed else 1 // (2 * len(x))  # the division of Python 2
    run.watch(net, xv, lambda: minus_error(output(net, xv), yv))
    for epoch in run.epochs(10):
        for step in range(50):
            optimizer.zero_grad()
            error = net(x) - y
            loss = factor * (error.T @ error).sum()
            loss.backward()
            run.batch()
            optimizer.step()
