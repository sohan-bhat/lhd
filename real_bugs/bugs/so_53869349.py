"""Keras prediction returns the same results each time

library  Keras
symptom  the prediction is the same for each row, with 1 for the first class and 0 for the second class
kind     input scale
defect   the raw input values of about 1,700 to 2,500 are not normalized
fix      every column gets a mean of 0 and a standard deviation of 1
data     stand-in, 2,312 generated rows with the four columns of the post, and no early stop
"""
from realbugs.kit import *


def rows(count):
    """Rows like the nine in the post, where both classes have a low and a high level of every column."""
    rng = np.random.default_rng(0)
    low, high = [1680, 2390, 1750, 1800], [1770, 2500, 2050, 1920]
    level = rng.integers(0, 2, (count, 1)) == [0, 1, 1, 1]
    noise = rng.normal(size=(count, 4))
    x = np.where(level, high, low) + noise * [10, 25, 30, 25]
    return x.round(), (noise.sum(axis=1) > 0).astype(int)


def program(fixed, run):
    (x, y), (xv, yv) = split(*rows(3083))
    if fixed:
        mean, std = x.mean(axis=0), x.std(axis=0)
        x, xv = (x - mean) / std, (xv - mean) / std
    model = Sequential([
        Input((4,)),
        layers.Dense(25, activation="relu"),
        layers.Dense(25, activation="relu"),
        layers.Dense(2, activation="softmax"),
    ])
    model.compile(optimizer="adam", loss="categorical_crossentropy")
    run.fit(model, x, one_hot(y, 2), epochs=20, batch_size=32, probe=xv,
            score=lambda: accuracy(output(model, xv), yv))
