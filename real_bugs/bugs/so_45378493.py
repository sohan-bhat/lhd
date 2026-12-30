"""Why does a binary Keras CNN always predict 1?

library  Keras
symptom  all 970 test rows get class 1, where 362 rows belong to class 0
kind     last activation
defect   a softmax on a single output is always 1
fix      a sigmoid output
data     stand-in, 6,000 generated price windows of 10 steps and 4 columns with 63% of class 1
"""
from realbugs.kit import *


def prices(count=8000):
    rng = np.random.default_rng(0)
    y = (rng.random(count) < 0.63).astype(int)
    level = rng.normal(size=(count, 1, 1))
    trend = (2 * y.reshape(-1, 1, 1) - 1) * np.arange(10).reshape(1, 10, 1) * 0.04
    return split(0.8 * level + trend + rng.normal(size=(count, 10, 4)) * 0.3, y)


def program(fixed, run):
    (x, y), (xv, yv) = prices()
    model = Sequential([
        Input((10, 4)),
        layers.Conv1D(16, 4, padding="same"),
        layers.BatchNormalization(),
        layers.LeakyReLU(negative_slope=0.3),
        layers.Dropout(0.2),
        layers.Conv1D(8, 4, padding="same"),
        layers.BatchNormalization(),
        layers.LeakyReLU(negative_slope=0.3),
        layers.Dropout(0.2),
        layers.Flatten(),
        layers.Dense(64),
        layers.BatchNormalization(),
        layers.LeakyReLU(negative_slope=0.3),
        layers.Dense(1),
        layers.Activation("sigmoid" if fixed else "softmax"),
    ])
    model.compile(optimizer="adam", loss="binary_crossentropy")
    run.fit(model, x, y, epochs=20, batch_size=128, probe=xv, score=lambda: binary_accuracy(output(model, xv), yv))
