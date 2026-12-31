"""Tensorflow - I get inaccurate predictions, NaN and infinite values when trying to predict price

library  TensorFlow 1, rebuilt in PyTorch
symptom  the predictions become infinite and then NaN with the squared error as the loss
kind     input scale
defect   raw columns such as the zipcode and the size of the lot go into plain gradient descent
fix      the data is normalized with StandardScaler
data     stand-in, 10,000 generated houses with the 18 columns of the post in the same units
"""
from sklearn.preprocessing import StandardScaler

from realbugs.kit import *


def houses(count):
    """The 18 columns of the post, from the bedrooms to the lots of the 15 nearest houses, and the price in dollars."""
    rng = np.random.default_rng(0)
    size = rng.normal(size=count)
    living, lot = np.rint(1900 * np.exp(0.4 * size)), np.rint(8000 * np.exp(rng.normal(0, 0.7, count)))
    basement = np.rint(living * rng.choice([0, 0.35], count, p=[0.6, 0.4]))
    grade = np.clip(np.rint(7.5 + size + rng.normal(0, 0.6, count)), 3, 13)
    lat = rng.uniform(47.2, 47.8, count)
    waterfront, view = rng.random(count) < 0.01, rng.choice(5, count, p=[0.9, 0.02, 0.04, 0.02, 0.02])
    x = np.stack([
        np.clip(np.rint(3.4 + 0.5 * size + rng.normal(0, 0.7, count)), 1, 8),
        np.clip(np.rint(8.5 + 2 * size + rng.normal(0, 2, count)), 3, 24) / 4,
        living, lot, rng.choice([1, 1.5, 2, 3], count, p=[0.5, 0.1, 0.37, 0.03]), waterfront, view,
        rng.choice([3, 4, 5], count, p=[0.65, 0.27, 0.08]), grade, living - basement, basement,
        rng.integers(1900, 2016, count), np.where(rng.random(count) < 0.04, 2005, 0),
        rng.integers(98001, 98200, count), lat, rng.uniform(-122.5, -121.7, count),
        np.rint(living * np.exp(rng.normal(0, 0.25, count))), np.rint(lot * np.exp(rng.normal(0, 0.3, count))),
    ], axis=1)
    price = 200 * living + 80000 * (grade - 6) + 600000 * (lat - 47.5) + 500000 * waterfront + 50000 * view
    return x, np.maximum(75000, np.rint(price + rng.normal(0, 100000, count)))[:, None]


def program(fixed, run):
    x, y = houses(11000)
    if fixed:
        x = StandardScaler().fit(x[:10000]).transform(x)
    x, y = torch.tensor(x).float(), torch.tensor(y).float()
    xv, yv = x[10000:], y[10000:]
    model = nn.Linear(18, 1)
    nn.init.ones_(model.weight)
    nn.init.ones_(model.bias)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.003)
    run.watch(model, xv, lambda: minus_error(output(model, xv), yv))
    for epoch in run.epochs(20):
        for i in range(50 * epoch - 50, 50 * epoch):
            j = i * 10
            optimizer.zero_grad()
            loss = ((model(x[j:j + 10]) - y[j:j + 10]) ** 2).sum()
            loss.backward()
            run.batch()
            optimizer.step()
