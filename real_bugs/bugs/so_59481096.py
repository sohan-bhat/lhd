"""Keras network not training

library  Keras
symptom  the slope is -0.1879 after the first epoch and stays there for all 2,000 epochs
kind     loss
defect   binary_crossentropy as the loss for a line, with targets from 7 to 15
fix      the mean absolute error as the loss
data     same, the five points of the post
"""
from realbugs.kit import *


def program(fixed, run):
    x = np.arange(1.0, 6.0)[:, None]
    y = x * 2 + 5
    xv = np.arange(1.5, 7.0)[:, None]
    model = Sequential([Input(shape=(1,)), layers.Dense(1, activation="linear")])
    model.compile(loss="mean_absolute_error" if fixed else "binary_crossentropy", optimizer=keras.optimizers.SGD(learning_rate=0.01))
    run.watch(model, xv, lambda: minus_error(output(model, xv), xv * 2 + 5))
    for epoch in run.epochs(20):
        model.fit(x, y, epochs=100, batch_size=5, verbose=0, callbacks=[run.batches()])
