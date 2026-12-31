"""Tensorflow Multivariate linear regression results in NaN

library  TensorFlow 1, rebuilt in PyTorch
symptom  all printed results are nan
kind     input scale
defect   the raw columns of the house table, with values of several hundred, go into gradient descent
fix      every column gets a mean of 0 and a standard deviation of 1
data     stand-in, 80 generated houses for the training, with the columns and units of the Boston table
"""
from sklearn.preprocessing import StandardScaler

from realbugs.kit import *


def houses(rows):
    rng = np.random.default_rng(0)
    mean = [3.6, 11.4, 11.1, 0.07, 0.55, 6.3, 68.6, 3.8, 9.5, 408, 18.5, 357, 12.7]
    deviation = [8.6, 23.3, 6.9, 0.25, 0.12, 0.7, 28.1, 2.1, 8.7, 168, 2.2, 91, 7.1]
    direction = [-1, 1, -1, 1, -1, 1, -1, 1, -1, -1, -1, 1, -1]
    worth = rng.normal(size=(rows, 1))
    x = np.abs(mean + (0.8 * worth * direction + 0.6 * rng.normal(size=(rows, 13))) * deviation)
    return x, (22.5 + 9 * worth[:, 0] + rng.normal(0, 2, rows)).clip(5, 50)


def program(fixed, run):
    x, y = houses(280)
    if fixed:
        x = StandardScaler().fit(x[:80]).transform(x)
    x, y = torch.tensor(x).float(), torch.tensor(y).float()
    x, y, xv, yv = x[:80], y[:80], x[80:], y[80:]
    m = len(x) - 1
    model = nn.Linear(13, 1)
    nn.init.zeros_(model.weight)
    nn.init.constant_(model.bias, 0.5)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    run.watch(model, xv, lambda: minus_error(output(model, xv), yv))
    for epoch in run.epochs(10):
        for _ in range(50):
            for i in range(len(x)):
                optimizer.zero_grad()
                loss = ((model(x[i:i + 1]) - y[i]) ** 2).sum() / (2 * m)
                loss.backward()
                run.batch()
                optimizer.step()
