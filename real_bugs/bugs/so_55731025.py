"""Keras model.predict always predicts 1

library  Keras
symptom  the loss stays at 0.8572 for 15 epochs and every prediction is 1
kind     last activation
defect   a softmax on a single output for a regression always gives 1
fix      no activation on the last layer
data     stand-in, 1,932 generated daily prices with the rise and fall of bitcoin from 2014 to 2019
"""
from realbugs.kit import *


def prices():
    """Daily prices with the newest day first, as in the post."""
    days = [0, 378, 897, 1096, 1257, 1339, 1446, 1497, 1567, 1778, 1809, 1931]
    dollars = [770, 180, 760, 1000, 2900, 4800, 19400, 7000, 8000, 6300, 3200, 5200]
    noise = np.random.default_rng(0).normal(size=1932) * 0.03
    return np.exp(np.interp(np.arange(1932), days, np.log(dollars)) + noise)[::-1]


def program(fixed, run):
    data = prices()
    data = (data - data.min()) / (data.max() - data.min())
    x, y = data[365:-1].reshape(-1, 1, 1), data[366:]
    xv, yv = data[:364].reshape(-1, 1, 1), data[1:365]
    model = Sequential([
        Input((None, 1)),
        layers.LSTM(4),
        layers.Dense(1, activation=None if fixed else "softmax"),
    ])
    model.compile(optimizer="adam", loss="mean_squared_error")
    run.fit(model, x, y, epochs=15, batch_size=32, probe=xv, score=lambda: minus_error(output(model, xv), yv))
