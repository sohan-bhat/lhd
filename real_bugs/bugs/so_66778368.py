"""Pytorch linear regression loss increase

library  PyTorch
symptom  the loss grows from 4.7e19 to 1.7e26 and 6.0e32, and is inf after three rounds
kind     loss
defect   MSELoss with reduction sum adds up the errors of a whole batch, so the steps are far too large
fix      MSELoss with reduction mean
data     same, the 1,000 points of the generator in the post, and 1,000 new points for the score
"""
from realbugs.kit import *


def rand_series(rng, size):
    x = np.linspace(-100, 100, size)
    rng.shuffle(x)
    base_y = 20 * np.sin(2 * math.pi / 200 * x)
    return x, base_y + 10 * rng.random(size)


def powers(x):
    """A column of ones and the powers 1 to 5 of x, each from 0 to 1."""
    x = np.stack([x ** power for power in range(1, 6)], axis=1)
    x = (x - x.min(axis=0)) / np.ptp(x, axis=0)
    return torch.tensor(np.column_stack([np.ones(len(x)), x])).float()


def program(fixed, run):
    rng = np.random.default_rng(0)
    (x_one, y), (xv, yv) = rand_series(rng, 1000), rand_series(rng, 1000)
    x, xv, y = powers(x_one), powers(xv), torch.tensor(y).float()
    model = nn.Linear(6, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.002)
    loss_func = nn.MSELoss(reduction="mean" if fixed else "sum")
    run.watch(model, xv, lambda: minus_error(output(model, xv), yv))
    for epoch in run.epochs(10):
        for _ in range(5):
            rows = torch.randint(0, len(x), (400,))
            optimizer.zero_grad()
            y_hat = model(x[rows])
            loss = loss_func(y_hat, y[rows])  # 400x1 against 400 values, as in the post
            loss.backward()
            run.batch()
            optimizer.step()
