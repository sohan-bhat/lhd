"""Tensorflow - Linear Regression: Not proper able to do proper plotting

library  TensorFlow 1, rebuilt in PyTorch
symptom  the prediction is a flat line of large negative values, while all observations are positive
kind     loss
defect   the mean squared error is divided again by 2 times the 967 rows, so every step is tiny
fix      the plain mean squared error
data     stand-in, 967 generated rows with 17 features and positive targets of about 3 to 7
"""
from realbugs.kit import *


def program(fixed, run):
    (x, y), (xv, yv) = numbers(1290, 17)
    y, yv = 5 + 2 * y[:, None], 5 + 2 * yv[:, None]
    mean, std = x.mean(axis=0), x.std(axis=0)
    x, xv, y = [torch.tensor(a).float() for a in ((x - mean) / std, (xv - mean) / std, y)]
    model = nn.Sequential(nn.Linear(17, 5), nn.Sigmoid(), nn.Linear(5, 5), nn.Sigmoid(),
                          nn.Linear(5, 3), nn.Sigmoid(), nn.Linear(3, 1))
    for layer in model[::2]:
        nn.init.normal_(layer.weight, std=math.sqrt(2 / layer.in_features))
        nn.init.uniform_(layer.bias, -1.0, 1.0)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    run.watch(model, xv, lambda: minus_error(output(model, xv), yv))
    for epoch in run.epochs(10):
        for step in range(20):
            optimizer.zero_grad()
            cost = ((model(x) - y) ** 2).mean()
            if not fixed:
                cost = cost / (2 * len(x))
            cost.backward()
            run.batch()
            optimizer.step()
