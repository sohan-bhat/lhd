"""Neural Network doesn't learn - simple classification problem

library  Keras
symptom  a cost of 1.41 and an accuracy of 0.2 for four classes after 30 epochs
kind     last activation
defect   a sigmoid on the four outputs with sparse_categorical_crossentropy
fix      a softmax on the last layer, and relu in the hidden layer
data     same, the generator of the post with 180 rows, with 300 epochs because the post tried several numbers
"""
from realbugs.kit import *


def rows(rng, count):
    y = rng.integers(0, 4, count)
    return (y[:, None] + rng.uniform(-0.2, 0.2, (count, 2)) + 1).astype(np.float32), y


def program(fixed, run):
    rng = np.random.default_rng(0)
    (x, y), (xv, yv) = rows(rng, 180), rows(rng, 1000)
    model = Sequential([
        Input((2,)),
        layers.Dense(8, activation="relu" if fixed else "sigmoid"),
        layers.Dense(4, activation="softmax" if fixed else "sigmoid"),
    ])
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy")
    run.watch(model, xv, lambda: accuracy(output(model, xv), yv))
    for epoch in run.epochs(15):
        model.fit(x, y, validation_split=0.10, epochs=20, verbose=0, callbacks=[run.batches()])
