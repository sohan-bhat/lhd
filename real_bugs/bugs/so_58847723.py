"""Keras Network is not learning

library  Keras
symptom  the loss and the accuracy do not change in 1,000 epochs or more
kind     last activation
defect   sigmoid layers only give outputs from 0 to 1, and the targets go from minus 4 to 4
fix      linear activations in all layers
data     same, the numbers from minus 4 to 4 with the input as the target and the last two rows held out
"""
from realbugs.kit import *


def program(fixed, run):
    data = np.arange(-4, 5, dtype=np.float32).reshape(-1, 1, 1)
    x, xv = data[:-2], data[-2:]
    activation = "linear" if fixed else "sigmoid"
    model = Sequential([Input(shape=(None, 1))])
    for units in (100, 100, 100, 1):
        model.add(layers.Dense(units, activation=activation))
    model.compile(loss="mean_squared_error", optimizer="adam")
    run.watch(model, data, lambda: minus_error(output(model, xv), xv))
    for epoch in run.epochs(20):
        for step in range(50):  # one epoch of the post is one batch with all seven rows
            model.train_on_batch(x, x)
            run.batch()
