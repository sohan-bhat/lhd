"""Tensorflow regression neural network outputting the same number for everything

library  Keras
symptom  the network outputs the same number for every image, close to the mean of all labels
kind     input scale
defect   raw pixels from 0 to 255
fix      pixels divided by 255
data     stand-in, 400 generated images of 128x128 with a larger disc for a larger label, and 75 epochs
"""
from realbugs.kit import *


def pictures(rng, count):
    """A bright disc on a noisy dark ground, with labels from 0.5 to 10 that lose the decimals as in the post."""
    labels = rng.uniform(0.5, 10, count)
    row, column = np.indices((128, 128)) - 63.5
    disc = row ** 2 + column ** 2 < (6 + 4 * labels[:, None, None]) ** 2
    return (60 + 130 * disc + rng.normal(0, 20, (count, 128, 128))).clip(0, 255).astype(np.float32), labels.astype(int)


def program(fixed, run):
    rng = np.random.default_rng(0)
    (x, y), (xv, yv) = pictures(rng, 400), pictures(rng, 103)
    if fixed:
        x, xv = x / 255, xv / 255
    model = Sequential([
        Input((128, 128)),
        layers.Flatten(),
        layers.Dense(64, activation="relu"),
        layers.Dense(1),
    ])
    model.compile(loss="mean_squared_error", optimizer="adam")
    run.watch(model, xv, lambda: minus_error(output(model, xv), yv))
    for epoch in run.epochs(15):
        model.fit(x, y, epochs=5, verbose=0, callbacks=[run.batches()])
