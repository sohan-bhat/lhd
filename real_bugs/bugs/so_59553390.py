"""Keras LSTM Model not learning

library  Keras
symptom  the loss stays at 0.4716 for all ten epochs
kind     last activation
defect   a softmax on a single output in a regression
fix      a linear output
data     stand-in, a generated index price and volume, both scaled to 0 to 1, with 200 steps instead of 10
"""
from realbugs.kit import *


def scaled(values):
    values = (values - values.min()) / (values.max() - values.min())
    return values.reshape(-1, 1, 1).astype(np.float32)


def program(fixed, run):
    rng = np.random.default_rng(0)
    close = 10000 * np.exp(np.cumsum(rng.normal(0.0009, 0.01, 1112)))[::-1]  # the newest day is first
    volume = 2e8 * np.exp(rng.normal(0, 0.4, 1112))
    prices, volumes, y = scaled(close[:-1]), scaled(volume[:-1]), scaled(close[1:])[:, 0]
    price, amount = Input(shape=(1, 1)), Input(shape=(1, 1))
    h = layers.Concatenate(axis=1)([layers.LSTM(128)(price), layers.LSTM(128)(amount)])
    h = layers.Dense(128, activation="relu")(h)
    h = layers.Dense(64, activation="relu")(h)
    outputs = layers.Dense(1, activation="linear" if fixed else "softmax")(h)
    model = Model(inputs=[price, amount], outputs=outputs)
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=0.001), loss="mse")
    xv, yv = (prices[1000:], volumes[1000:]), y[1000:]
    run.watch(model, xv, lambda: minus_error(output(model, xv), yv))
    for epoch in run.epochs(10):
        for step in range(20):  # every step takes all rows, as with the batch size of the post
            model.train_on_batch([prices[:1000], volumes[:1000]], y[:1000])
            run.batch()
