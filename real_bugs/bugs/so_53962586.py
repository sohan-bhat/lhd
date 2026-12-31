"""How to see why a keras / tensorflow model is getting stuck?

library  Keras
symptom  the accuracy is stuck at 0.2061 for 150 epochs, and the loss is negative, at -24.2
kind     labels
defect   the labels are 0 to 4, and the sigmoid output ranges from 0 to 1
fix      the labels are divided by the largest label
data     stand-in, 10,000 generated pets with the 18 raw columns, and 3,000 of the 22,500 steps
"""
from realbugs.kit import *


def pets(count):
    """Raw columns with the ranges of the table of the post, and the five speeds with a share of 21 percent for 1."""
    rng = np.random.default_rng(0)
    kind, age = rng.integers(1, 3, count), rng.exponential(10, count).round().clip(0, 255)
    mixed = rng.random(count) < 0.8
    breed1 = np.where(mixed, rng.choice([264, 265, 266, 307], count, p=[0.05, 0.3, 0.5, 0.15]), rng.integers(1, 250, count))
    breed2 = np.where(rng.random(count) < 0.7, 0, rng.integers(1, 308, count))
    colors = [rng.integers(1, 8, count), rng.integers(0, 8, count), rng.integers(0, 8, count)]
    small = [rng.integers(1, high + 1, count) for high in (3, 4, 3, 3, 3, 3, 3)]
    quantity, video, photos = 1 + rng.poisson(0.6, count), rng.poisson(0.06, count), rng.poisson(3.9, count)
    fee = np.where(rng.random(count) < 0.85, 0, rng.integers(1, 500, count))
    x = np.column_stack([kind, age, breed1, breed2, small[0], *colors, *small[1:], quantity, fee, video, photos])
    value = 0.08 * age + 1.5 * mixed - 0.4 * photos + 0.5 * small[5] + rng.normal(0, 0.7, count)
    return x.astype(np.float32), np.digitize(value, np.quantile(value, [0.027, 0.233, 0.502, 0.72])).astype(np.float32)


def program(fixed, run):
    (x, y), (xv, yv) = split(*pets(12000), 1 / 6)
    top = 4 if fixed else 1
    model = Sequential([
        Input((18,)),
        layers.Dense(18, activation="relu"),
        layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(loss="binary_crossentropy", optimizer="adam")
    run.watch(model, xv, lambda: minus_error(output(model, xv) * top, yv))
    for epoch in run.epochs(15):
        model.fit(x, y[:, None] / top, epochs=2, batch_size=100, verbose=0, callbacks=[run.batches()])
