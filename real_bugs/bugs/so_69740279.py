"""Transfer Learning Audio classification

library  Keras
symptom  the training accuracy stays at 40 percent and the validation accuracy at 10 in all epochs
kind     last activation
defect   no softmax on the last layer for sparse_categorical_crossentropy, and a softmax on the hidden layer
fix      relu on the hidden layer and softmax on the last layer
data     stand-in, 130 generated sound vectors of 1,024 numbers of 0 and more, in nine classes of insects
"""
from realbugs.kit import *


def embeddings(count):
    """Every class has some active numbers of its own, and other numbers are active in every sound."""
    rng = np.random.default_rng(0)
    y = np.arange(count) % 9
    own = rng.exponential(0.4, (9, 1024)) * (rng.random((9, 1024)) < 0.1)
    shared = rng.exponential(0.2, 1024) * (rng.random(1024) < 0.3)
    return (own[y] + shared + rng.normal(0, 0.15, (count, 1024))).clip(0).astype(np.float32), y


def program(fixed, run):
    x, y = embeddings(430)
    (x, y), (xv, yv) = (x[:130], y[:130]), (x[130:], y[130:])
    my_model = Sequential([
        Input(shape=(1024,)),
        layers.Dense(256, activation="relu" if fixed else "softmax"),
        layers.Dense(9, activation="softmax" if fixed else None),
    ])
    my_model.compile(optimizer="adam", loss="sparse_categorical_crossentropy")
    run.fit(my_model, x, y, epochs=10, batch_size=5, probe=xv, score=lambda: accuracy(output(my_model, xv), yv))
