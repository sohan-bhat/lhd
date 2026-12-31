"""Keras nn loss is inf/nan

library  Keras
symptom  with 20 rows the loss is infinite after 100 epochs and NaN after 200 epochs
kind     learning rate
defect   the default learning rate of SGD is much too high for inputs up to 19
fix      Adam with a learning rate of 0.1
data     same, the 20 rows of the post
"""
from realbugs.kit import *


def program(fixed, run):
    xs = np.arange(20.0)[:, None]
    ys = 0.5 + 0.5 * xs
    xv = np.arange(0.5, 19.0)[:, None]
    model = Sequential([Input(shape=(1,)), layers.Dense(units=1)])
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=0.1) if fixed else "sgd", loss="mean_squared_error")
    run.watch(model, xv, lambda: minus_error(output(model, xv), 0.5 + 0.5 * xv))
    for epoch in run.epochs(20):
        model.fit(xs, ys, epochs=25, verbose=0, callbacks=[run.batches()])
