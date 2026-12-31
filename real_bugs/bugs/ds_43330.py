"""tensorflow simple regression nan after >29 observations

library  TensorFlow 1, rebuilt in PyTorch
symptom  the slope and the intercept are NaN for 40 points, and 25 points work
kind     loss
defect   the loss adds up the errors of all points, so the steps grow with the number of points
fix      the mean of the squared errors
data     same, 40 new points in every run from the generator of the post, and 200 fixed points for the score
"""
from realbugs.kit import *


def points(rng, n):
    x_data = np.linspace(0, 10, n) + rng.uniform(-1.5, 1.5, n)
    y_label = np.linspace(0, 10, n) + rng.uniform(-1.5, 1.5, n)
    return x_data[:, None].astype(np.float32), y_label[:, None].astype(np.float32)


def program(fixed, run):
    (x_data, y_label), (xv, yv) = points(np.random, 40), points(np.random.default_rng(0), 200)
    x_data, y_label = torch.tensor(x_data), torch.tensor(y_label)
    line = nn.Linear(1, 1)
    nn.init.constant_(line.weight, 0.39)
    nn.init.constant_(line.bias, 0.2)
    optimizer = torch.optim.SGD(line.parameters(), lr=0.001)
    run.watch(line, xv, lambda: minus_error(output(line, xv), yv))
    for epoch in run.epochs(10):
        for i in range(100):
            y_hat = line(x_data)
            error = ((y_hat - y_label) ** 2).mean() if fixed else ((y_label - y_hat) ** 2).sum()
            optimizer.zero_grad()
            error.backward()
            run.batch()
            optimizer.step()
