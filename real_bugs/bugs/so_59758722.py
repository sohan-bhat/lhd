"""Keras NN loss is 1

library  Keras
symptom  the loss stays at 1 in every epoch
kind     last activation
defect   a relu on the output of a regression, where most of the scaled targets are negative
fix      a linear output
data     stand-in, 8,000 generated rows with the raw numbers of 20 shops, 20 categories, 30 items and 12 months
"""
from realbugs.kit import *


def sales(rng, count):
    """The numbers of the shop, the category, the item and the month, and the revenue."""
    shop, category, item, month = [rng.integers(0, size, count) for size in (20, 20, 30, 12)]
    revenue = 2000 * np.exp(0.09 * shop - 0.07 * category + 0.02 * item + 0.02 * month + rng.normal(0, 0.1, count))
    return np.stack([shop, category, item, month], 1).astype(np.float32), revenue.astype(np.float32)


def program(fixed, run):
    rng = np.random.default_rng(0)
    (x, y), (xv, yv) = sales(rng, 8000), sales(rng, 2000)
    mean, std = y.mean(), y.std()
    y, yv = (y - mean) / std, (yv - mean) / std
    model = Sequential([
        Input(shape=(4,)),
        layers.Dense(30, activation="relu"),
        layers.Dense(30, activation="relu"),
        layers.Dense(1, activation="linear" if fixed else "relu"),
    ])
    model.compile(loss="mean_squared_error", optimizer="rmsprop")
    run.watch(model, xv, lambda: minus_error(output(model, xv), yv))
    for epoch in run.epochs(13):
        model.fit(x, y, batch_size=128, epochs=4, verbose=0, callbacks=[run.batches()])
