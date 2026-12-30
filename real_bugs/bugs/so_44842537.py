"""Linear Regression model On tensorflow can't learn bias

library  TensorFlow 1, rebuilt in PyTorch
symptom  the slope becomes 3 and the bias stays at 0 instead of 10
kind     optimizer
defect   one sample per step makes SGD unstable, so the learning rate is only 0.000001
fix      the Adam optimizer with a larger learning rate, still with one sample per step
data     same, the line 3x plus 10 for x from 0 to 999
"""
from realbugs.kit import *


def program(fixed, run):
    x = torch.arange(1000.0)[:, None]
    y = 3 * x + 10
    xv = torch.arange(0.5, 1000, 4)[:, None]
    model = nn.Linear(1, 1)
    nn.init.zeros_(model.weight)
    nn.init.zeros_(model.bias)
    if fixed:
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    else:
        optimizer = torch.optim.SGD(model.parameters(), lr=0.000001)
    run.watch(model, xv, lambda: minus_error(output(model, xv), 3 * xv + 10))
    for epoch in run.epochs(10):
        for i in range(1000):
            optimizer.zero_grad()
            loss = F.mse_loss(model(x[i:i + 1]), y[i:i + 1])
            loss.backward()
            run.batch()
            optimizer.step()
