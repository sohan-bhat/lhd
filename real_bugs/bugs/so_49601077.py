"""XOR neural network, the losses don't go down

library  MXNet Gluon, rebuilt in PyTorch
symptom  the losses do not go down in 100 epochs and always stay above 0.5
kind     start weights
defect   the default start weights between -0.07 and 0.07 are too small
fix      start weights between -1 and 1
data     same, the four rows of XOR
"""
from realbugs.kit import *


def program(fixed, run):
    x = torch.tensor([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    y = torch.tensor([[0.0], [1.0], [1.0], [0.0]])
    net = nn.Sequential(nn.Linear(2, 2), nn.Tanh(), nn.Linear(2, 1), nn.Tanh())
    scale = 1 if fixed else 0.07
    for layer in (net[0], net[2]):
        nn.init.uniform_(layer.weight, -scale, scale)
        nn.init.zeros_(layer.bias)
    trainer = torch.optim.SGD(net.parameters(), lr=0.3)
    run.watch(net, x, lambda: minus_error(output(net, x), y))
    for epoch in run.epochs(10):
        for _ in range(10):
            for data, label in minibatches(x, y, 1):
                trainer.zero_grad()
                loss = (net(data) - label).square().sum() / 2
                loss.backward()
                run.batch()
                trainer.step()
