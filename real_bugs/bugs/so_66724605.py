"""Linear Regression with Pytorch : constant loss

library  PyTorch
symptom  the loss does not change in 10 steps
kind     learning rate
defect   a learning rate of 0.0001 is too low for 10 steps
fix      a learning rate of 0.01
data     same, 100 points of the equation of the post
"""
from realbugs.kit import *


def program(fixed, run):
    time_steps = torch.arange(100) / 10
    x, xv = [torch.tensor([[10.0, 20.0]]) * torch.exp(-2 * t)[:, None] for t in (time_steps, time_steps + 0.05)]
    y, yv = 2 * x, 2 * xv
    model = nn.Linear(2, 2, bias=False)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01 if fixed else 0.0001)
    run.watch(model, xv, lambda: minus_error(output(model, xv), yv))
    for epoch in run.epochs(10):
        loss = F.mse_loss(y, model(x))
        loss.backward()
        run.batch()
        optimizer.step()
        optimizer.zero_grad()
