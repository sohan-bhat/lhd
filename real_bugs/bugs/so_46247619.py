"""Keras model not learning

library  Keras
symptom  the model does not learn anything and does not even fit 5 training rows in 10,000 epochs
kind     last activation
defect   a ReLU on the last layer of a regression
fix      no activation on the last layer
data     stand-in, 103 windows of a generated series and the next value from minus 1 to 1, for 450 steps
scale    filters and units divided by 2
"""
from realbugs.kit import *


def program(fixed, run):
    (x, y), (xv, yv) = windows(series(600), 50)
    x, y, xv = x[::4, :, None], y[::4], xv[:, :, None]
    model = Sequential([
        Input(shape=(50, 1)),
        layers.Conv1D(15, 3, activation="relu"),
        layers.Conv1D(20, 3, activation="relu"),
        layers.Conv1D(60, 3, activation="relu"),
        layers.Flatten(),
        layers.Dense(512, activation="relu"),
        layers.Dense(128, activation="relu"),
        layers.Dense(16, activation="relu"),
        layers.Dense(1, activation=None if fixed else "relu"),
    ])
    model.compile(loss="mse", optimizer=keras.optimizers.Adam())
    run.watch(model, xv, lambda: minus_error(output(model, xv), yv))
    for epoch in run.epochs(15):
        model.fit(x, y, batch_size=4096, epochs=30, verbose=0, callbacks=[run.batches()])
