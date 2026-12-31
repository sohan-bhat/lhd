"""Getting nan training cost in keras multivariate NN

library  Keras
symptom  the first training cost lies between 2,000 and 14,000, and all later costs are nan
kind     input scale
defect   raw columns with values up to 100 go into SGD with a learning rate of 0.01
fix      the data is scaled with StandardScaler
data     stand-in, 3,234 generated rows with the rain, range, temperature and humidity columns of the post
"""
from sklearn.preprocessing import StandardScaler

from realbugs.kit import *


def field(count):
    """Rain, range number, temperature and humidity at the edge of a field, and both air values inside the field."""
    rng = np.random.default_rng(0)
    rain = rng.exponential(3, count) * (rng.random(count) < 0.1)
    inside, edge = rng.uniform(5, 60, (2, count))
    heat = rng.normal(25, 5, count)
    humidity = np.clip(125 - 2 * heat + rng.normal(0, 8, count), 20, 99)
    x = np.column_stack([rain, inside, heat, humidity, 0.9 * rain, edge])
    air = np.column_stack([heat + 0.05 * (edge - inside), humidity + 0.2 * (inside - edge)])
    return x, air + rng.normal(0, [0.5, 2], (count, 2))


def program(fixed, run):
    x, y = [a.astype(np.float32) for a in field(3234)]
    x, y, xv, yv = x[:2584], y[:2584], x[2584:], y[2584:]
    if fixed:  # the targets of the working example in the answer also lie between 0 and 1
        scale_x, scale_y = StandardScaler().fit(x), StandardScaler().fit(y)
        x, xv, y = scale_x.transform(x), scale_x.transform(xv), scale_y.transform(y)
    model = Sequential([Input(shape=(6,)), layers.Dense(12), layers.Dense(8), layers.Dense(8), layers.Dense(2)])
    model.compile(loss="mse", optimizer="sgd")

    def score():
        out = output(model, xv)
        return minus_error(scale_y.inverse_transform(out) if fixed else out, yv)

    run.watch(model, xv, score)
    for epoch in run.epochs(10):
        for step in range(50):  # every step takes all rows, as in the post
            model.train_on_batch(x, y)
            run.batch()
