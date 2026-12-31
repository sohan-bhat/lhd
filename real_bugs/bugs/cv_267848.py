"""Struggling to make a neural network mimic a basic if statement

library  TensorFlow 1, rebuilt in PyTorch
symptom  the output is 0.33 for all inputs, also after 100,000 steps
kind     start weights
defect   the start weights are not centered at zero, and the inputs from 0.9 to 1.1 are not standardized
fix      start weights between -0.1 and 0.1, and inputs with a mean of 0 and a deviation of 1
data     same, the three rows of the post, and 18,000 of the 100,000 steps
"""
from realbugs.kit import *


def program(fixed, run):
    x, y = torch.tensor([[0.9], [1.0], [1.1]]), torch.tensor([[0.0], [1.0], [0.0]])
    if fixed:
        x = (x - x.mean()) / x.std(correction=0)
    net = nn.Sequential(
        nn.Linear(1, 10), nn.ReLU(),
        nn.Linear(10, 10), nn.ReLU(),
        nn.Linear(10, 1), nn.Sigmoid(),
    )
    for layer, low, high in ((net[0], 0.001, 0.01), (net[2], 0.001, 0.01), (net[4], -1, 1)):
        nn.init.uniform_(layer.weight, -0.1 if fixed else low, 0.1 if fixed else high)
        nn.init.zeros_(layer.bias)
    optimizer = torch.optim.SGD(net.parameters(), lr=0.01)
    run.watch(net, x, lambda: minus_error(output(net, x), y))
    for epoch in run.epochs(10):
        for i in range(1800):
            row = slice(i % 3, i % 3 + 1)
            optimizer.zero_grad()
            out = net(x[row])
            cost = -(y[row] * torch.log(out) + (1 - y[row]) * torch.log(1 - out)).mean()
            cost.backward()
            run.batch()
            optimizer.step()
