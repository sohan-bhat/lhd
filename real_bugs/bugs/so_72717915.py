"""Low accuracy on tensorflow project (Multiclass clasification)

library  Keras
symptom  accuracy is 0.03 and does not change between epochs
kind     loss
defect   categorical_crossentropy with class numbers as labels
fix      sparse_categorical_crossentropy
data     stand-in, 8,000 rows of 16 whole numbers from 0 to 15 for 26 letters
"""
from keras import ops

from realbugs.kit import *


def letters():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 26, 10000)
    x = rng.uniform(2, 13, size=(26, 16))[y] + rng.normal(size=(10000, 16)) * 1.5
    return split(np.clip(np.rint(x), 0, 15), y, 0.2)


def categorical_crossentropy(y, p):
    """The loss of old TensorFlow, where one class number is spread over all 26 outputs."""
    p = ops.clip(p / ops.sum(p, axis=-1, keepdims=True), 1e-7, 1 - 1e-7)
    return -ops.sum(ops.reshape(y, (-1, 1)) * ops.log(p), axis=-1)


def program(fixed, run):
    (x, y), (xv, yv) = letters()
    model = Sequential([
        Input((16,)),
        layers.Dense(128, activation="relu"),
        layers.Dense(64, activation="relu"),
        layers.Dense(32, activation="relu"),
        layers.Dense(26, activation="softmax"),
    ])
    model.compile(loss="sparse_categorical_crossentropy" if fixed else categorical_crossentropy,
                  optimizer=keras.optimizers.Adam(learning_rate=0.04))
    run.fit(model, x, y, epochs=10, probe=xv, score=lambda: accuracy(output(model, xv), yv))
