"""Why is this TensorFlow implementation vastly less successful than Matlab's NN?

library  TensorFlow before 1.0, rebuilt in PyTorch
symptom  the mean square difference ends at 0.002, which is about 7 orders of magnitude worse than Matlab
kind     optimizer
defect   plain gradient descent with a learning rate of 0.5 does not fit this problem
fix      the Adam optimizer with a learning rate of 0.1
data     same, 101 points of 1 divided by x, 1,001 points for the score, and 3,000 of the 4,001 steps
"""
from realbugs.kit import *


def program(fixed, run):
    x, xv = torch.linspace(0.2, 0.8, 101)[:, None], torch.linspace(0.2, 0.8, 1001)[:, None]
    model = nn.Sequential(nn.Linear(1, 10), nn.Sigmoid(), nn.Linear(10, 1))
    for layer in (model[0], model[2]):
        nn.init.trunc_normal_(layer.weight, std=0.1, a=-0.2, b=0.2)
        nn.init.constant_(layer.bias, 0.1)
    if fixed:
        optimizer = torch.optim.Adam(model.parameters(), lr=0.1)
    else:
        optimizer = torch.optim.SGD(model.parameters(), lr=0.5)
    run.watch(model, xv[::4], lambda: minus_error(output(model, xv), 1 / xv))
    for epoch in run.epochs(15):
        for step in range(200):
            optimizer.zero_grad()
            loss = F.mse_loss(model(x), 1 / x)
            loss.backward()
            run.batch()
            optimizer.step()
