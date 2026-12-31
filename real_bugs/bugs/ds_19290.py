"""No loss decay while learning Neural Network for X-OR operation in torch

library  Torch 7, rebuilt in PyTorch
symptom  the loss stays almost the same in all 10,000 epochs and the outputs are wrong
kind     hidden activation
defect   no activation after the first linear layer, and the four rows always come in the same order
fix      a tanh after the first linear layer and a random row in every step
data     same, the four rows of the post and all 10,000 epochs
"""
import random

from realbugs.kit import *


def program(fixed, run):
    inputs = torch.tensor([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    targets = torch.tensor([[0.0], [1.0], [1.0], [0.0]])
    # The post writes start weights to a field that Torch never reads, so the default start weights stay.
    m = nn.Sequential(
        nn.Linear(2, 2),
        nn.Tanh() if fixed else nn.Identity(),
        nn.Linear(2, 1),
        nn.Sigmoid(),
    )
    optimizer = torch.optim.SGD(m.parameters(), lr=0.01)
    run.watch(m, inputs, lambda: binary_accuracy(output(m, inputs), targets))
    for epoch in run.epochs(10):
        for step in range(4000):
            row = random.randrange(4) if fixed else step % 4
            optimizer.zero_grad()
            loss = F.binary_cross_entropy(m(inputs[row]), targets[row])
            loss.backward()
            run.batch()
            optimizer.step()
