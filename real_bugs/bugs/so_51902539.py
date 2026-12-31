"""Make a simple KERAS network for classification

library  Keras
symptom  the loss stays at 8.1130 and the accuracy at 0.4911 in every epoch
kind     input scale
defect   the inputs are raw differences of vectors with values such as 162,675
fix      the differences are divided by a constant for a range from 0 to 1
data     stand-in, 750 pairs of vectors with 10 values from 3,000 to 160,000, and half of the pairs match
"""
from realbugs.kit import *


def pairs():
    """The differences of two vectors, which are smaller for two images of the same class."""
    rng = np.random.default_rng(0)
    size = 10 ** rng.uniform(3.5, 5.2, 10)
    same = rng.random(750) < 0.5
    v1, other = size * (1 + 0.3 * rng.normal(size=(2, 750, 10)))
    near = v1 + 0.1 * size * rng.normal(size=(750, 10))
    return split(np.abs(v1 - np.where(same[:, None], near, other)), same.astype(np.float32))


def program(fixed, run):
    (x, y), (xv, yv) = pairs()
    if fixed:
        x, xv = x / x.max(), xv / x.max()
    model = Sequential([
        Input((10,)),
        layers.Dense(10, activation="relu", kernel_initializer="uniform"),
        layers.Dense(6, activation="relu", kernel_initializer="uniform"),
        layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(loss="binary_crossentropy", optimizer="rmsprop")
    run.fit(model, x, y, epochs=20, batch_size=5, probe=xv, score=lambda: binary_accuracy(output(model, xv), yv))
