"""Pytorch MSE loss function nan during training

library  PyTorch
symptom  the loss is nan from the first printed epoch on
kind     input scale
defect   raw house columns of up to 700, and targets with the shape (5) against outputs with the shape (5, 1)
fix      the inputs minus the mean and divided by the standard deviation, and targets with the shape (5, 1)
data     stand-in, 506 generated houses with the 13 columns and the units of the Boston table
"""
from realbugs.kit import *

MEAN = np.array([3.6, 11.4, 11.1, 0.07, 0.55, 6.3, 68.6, 3.8, 9.5, 408.2, 18.5, 356.7, 12.7])
STD = np.array([8.6, 23.3, 6.9, 0.25, 0.12, 0.7, 28.1, 2.1, 8.7, 168.5, 2.2, 91.3, 7.1])
WORTH = np.array([-1, 1, -1, 1, -1, 1, -1, 1, -1, -1, -1, 1, -1])  # the direction in which each column moves the price


def houses(rng, count):
    worth = rng.normal(size=(count, 1))
    x = np.abs(MEAN + STD * (0.6 * worth * WORTH + 0.8 * rng.normal(size=(count, 13))))
    price = (22.5 + 9 * worth[:, 0] + rng.normal(0, 2, count)).clip(5, 50)
    return torch.tensor(x).float(), torch.tensor(price).float()


def program(fixed, run):
    rng = np.random.default_rng(0)
    (x, y), (xv, yv) = houses(rng, 506), houses(rng, 500)
    if fixed:
        mean, std = x.mean(), x.std()
        x, xv, y = (x - mean) / std, (xv - mean) / std, y.view(-1, 1)
    model = nn.Linear(13, 1)
    opt = torch.optim.SGD(model.parameters(), lr=1e-5)
    run.watch(model, xv, lambda: minus_error(output(model, xv), yv))
    for epoch in run.epochs(10):
        for _ in range(10):
            for xb, yb in minibatches(x, y, 5):
                loss = F.mse_loss(model(xb), yb)
                loss.backward()
                run.batch()
                opt.step()
                opt.zero_grad()
