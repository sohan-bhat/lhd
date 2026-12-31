"""How to train a simple linear regression model with SGD in pytorch successfully?

library  PyTorch
symptom  the error stays at about 2.01 for 20,000 steps, but should reach 0
kind     loss
defect   outputs of shape (3, 1) minus targets of shape (3) give the differences of all 9 pairs
fix      outputs of shape (3), so every output meets only the right target
data     same, five points of a sine curve with powers of x up to 4, and 101 points for the score
"""
from realbugs.kit import *


def curve(count):
    x = np.linspace(0, 1, count)
    return torch.tensor(np.vander(x, 5, increasing=True)).float(), torch.tensor(np.sin(2 * np.pi * x)).float()


def program(fixed, run):
    (X, Y), (xv, yv) = curve(5), curve(101)
    mdl = nn.Sequential(nn.Linear(5, 1, bias=False))
    optimizer = torch.optim.SGD(mdl.parameters(), lr=0.0002)
    run.watch(mdl, xv, lambda: minus_error(output(mdl, xv), yv))
    for epoch in run.epochs(10):
        for _ in range(2000):
            batch = torch.randperm(5)[:3]
            y_pred = mdl(X[batch])
            if fixed:
                y_pred = y_pred.view(-1)
            loss = (y_pred - Y[batch]).pow(2).sum() / 3
            optimizer.zero_grad()
            loss.backward()
            run.batch()
            optimizer.step()
