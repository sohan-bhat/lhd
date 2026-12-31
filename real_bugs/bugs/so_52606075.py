"""Getting nan value in Output in Tensorflow

library  TensorFlow 1, rebuilt in PyTorch
symptom  w and b are nan after 10,000 steps
kind     learning rate
defect   the training diverges with a learning rate of 0.01
fix      a learning rate of 0.001
data     same, the four rows of the post
"""
from realbugs.kit import *


def program(fixed, run):
    x = torch.tensor([[2.5], [5.6], [7.8], [8.9]])
    y = torch.tensor([[6.7], [6.7], [8.9], [5.4]])
    model = nn.Linear(1, 1)
    nn.init.normal_(model.weight)
    nn.init.normal_(model.bias)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.001 if fixed else 0.01)
    run.watch(model, x, lambda: minus_error(output(model, x), y))
    for epoch in run.epochs(20):
        for step in range(500):
            optimizer.zero_grad()
            cost = ((y - model(x)) ** 2).sum()
            cost.backward()
            run.batch()
            optimizer.step()
