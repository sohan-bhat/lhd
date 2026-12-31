"""How to prepare a dataset for Keras?

library  Keras
symptom  a test loss of 13.97 on a simple dataset
kind     last activation
defect   a softmax over one output
fix      a sigmoid on the last layer
data     same, 10,000 of the 20,000 rows of the post, half with only ones and half with only zeros
"""
from realbugs.kit import *


def rows(count):
    y = np.repeat(np.float32([1, 0]), count)
    return np.repeat(y[:, None], 128, axis=1), y


def program(fixed, run):
    (x, y), (xv, yv) = rows(5000), rows(100)
    model = Sequential([
        Input((128,)),
        layers.Dense(50, activation="relu"),
        layers.Dropout(0.2),
        layers.Dense(50, activation="relu"),
        layers.Dropout(0.2),
        layers.Dense(1, activation="sigmoid" if fixed else "softmax"),
    ])
    model.compile(loss="binary_crossentropy", optimizer="rmsprop")
    run.fit(model, x, y[:, None], batch_size=128, epochs=10,
            probe=xv, score=lambda: binary_accuracy(output(model, xv), yv))
