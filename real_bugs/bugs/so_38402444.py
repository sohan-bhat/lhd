"""Loss not converging in Polynomial regression in Tensorflow

library  TensorFlow before 1.0, rebuilt in PyTorch
symptom  the loss does not converge
kind     learning rate
defect   a learning rate of 0.01 for inputs of up to 100, and targets of shape (1000) for outputs of shape (1000, 1)
fix      a learning rate of 0.00001, and targets of shape (1000, 1)
data     same, the 1,000 points of the post
"""
from realbugs.kit import *


def program(fixed, run):
    x = torch.linspace(0, 10, 1000)
    x, xv = [torch.stack([a, a ** 2], dim=1) for a in (x, x[:-1] + 0.005)]
    y, yv = x.sum(dim=1), xv.sum(dim=1)
    if fixed:
        y = y.reshape(1000, 1)
    model = nn.Linear(2, 1)
    for p in model.parameters():
        nn.init.normal_(p)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.00001 if fixed else 0.01)
    run.watch(model, xv, lambda: minus_error(output(model, xv), yv))
    for epoch in run.epochs(10):
        for step in range(10):  # 100 steps in all, as in the post
            loss = ((model(x) - y) ** 2).mean()
            optimizer.zero_grad()
            loss.backward()
            run.batch()
            optimizer.step()
