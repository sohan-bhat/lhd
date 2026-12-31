"""Keras gives nan when training categorical LSTM sequence-to-sequence model

library  Keras
symptom  the loss and all predictions are nan from the first epoch on
kind     last activation
defect   the last layer has no activation for categorical_crossentropy
fix      a softmax on the last layer
data     same, 1,000 sequences from the generator of the post
"""
from realbugs.kit import *


def labeled_sequences(count):
    """Ten digits in a random order, where one digit replaces another one, and the label 1 for both equal digits."""
    rng = np.random.default_rng(0)
    x, y = np.stack([rng.permutation(10) for _ in range(count)]), np.zeros((count, 10), int)
    for xs, ys in zip(x, y):
        i, j = rng.choice(10, 2, replace=False)
        xs[j] = xs[i]
        ys[i] = ys[j] = 1
    return x[:, :, None].astype(np.float32), one_hot(y, 2).reshape(count, 10, 2)


def program(fixed, run):
    x, y = labeled_sequences(1500)
    x, xv, y, yv = x[:1000], x[1000:], y[:1000], y[1000:]
    model = Sequential([
        Input((10, 1)),
        layers.LSTM(16, return_sequences=True),
        layers.Dense(2, activation="softmax" if fixed else None),  # the same as TimeDistributed(Dense(2))
    ])
    model.compile(loss="categorical_crossentropy", optimizer="adam")
    run.fit(model, x, y, epochs=20, batch_size=32, probe=xv, score=lambda: accuracy(output(model, xv), yv))
