"""Learn checksum rule with Keras

library  Keras
symptom  the loss does not decrease and the accuracy stays around 0.1
kind     last activation
defect   no softmax on the last layer with categorical_crossentropy
fix      a softmax on the last layer
data     same, the generator of the post with 10,000 numbers of nine digits
"""
from realbugs.kit import *


def program(fixed, run):
    value = np.round(np.random.default_rng(0).random(10000) * 1e9).astype(int)
    digits = value[:, None] // 10 ** np.arange(8, -1, -1) % 10
    x, y = one_hot(digits, 10).reshape(-1, 9, 10), one_hot(value % 10, 10)
    x, y, xv, yv = x[:8000], y[:8000], x[8000:], y[8000:]
    model = Sequential([
        Input((9, 10)),
        layers.Dense(50, activation="relu"),
        layers.Dense(30, activation="relu"),
        layers.Dense(20, activation="relu"),
        layers.Flatten(),
        layers.Dense(10, activation="softmax" if fixed else None),
    ])
    model.compile(loss="categorical_crossentropy", optimizer="sgd")
    run.fit(model, x, y, epochs=20, batch_size=50, probe=xv, score=lambda: accuracy(output(model, xv), yv))
