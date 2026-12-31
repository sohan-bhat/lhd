"""Recurrent neural network producing same predictions

library  Keras
symptom  the predictions are nearly the same number for every row
kind     batch or epochs
defect   a batch size of 1 gives rough gradients
fix      a larger batch size, here 100 as in a later test of the post
data     stand-in, 200 rows of a generated sales series, scaled to the range from 0 to 1, for 30 epochs
"""
from realbugs.kit import *


def program(fixed, run):
    sales = series(268)
    sales = (sales - sales.min()) / (sales.max() - sales.min())
    (x, y), (xv, yv) = windows(sales, 1)
    x, xv = x.reshape(-1, 1, 1), xv.reshape(-1, 1, 1)
    model = Sequential([
        Input((1, 1)),
        layers.LSTM(20, activation="tanh", bias_initializer="ones"),
        layers.Dense(1, activation="linear", bias_initializer="ones"),
    ])
    model.compile(loss="mean_squared_error", optimizer=keras.optimizers.Adam(learning_rate=0.1))
    run.watch(model, xv, lambda: minus_error(output(model, xv), yv))
    for epoch in run.epochs(10):
        model.fit(x, y[:, None], epochs=3, batch_size=100 if fixed else 1, verbose=0, callbacks=[run.batches()])
