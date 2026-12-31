"""Errors in making predictions using keras

library  Keras
symptom  the network always predicts 1, and the loss is 0.995
kind     last activation
defect   a softmax on a single output is always 1
fix      a sigmoid on the last layer
data     same, 10,000 points of a log normal density from 0 to 600
"""
from scipy.stats import lognorm

from realbugs.kit import *


def program(fixed, run):
    mu, sig = 5, 1
    data = np.linspace(0, 600, 10000)[:, None]
    labels = lognorm.pdf(data, sig, 0, np.exp(mu))
    x = np.random.default_rng(0).lognormal(mu, sig, (1000, 1))
    y = lognorm.pdf(x, sig, 0, np.exp(mu))
    model = Sequential()
    model.add(Input(shape=(1,)))
    model.add(layers.Dense(64, activation="sigmoid"))
    model.add(layers.Dense(64, activation="sigmoid"))
    model.add(layers.Dense(1, activation="sigmoid" if fixed else "softmax"))
    model.compile(optimizer=keras.optimizers.Adam(0.001), loss="mse")
    run.fit(model, data, labels, epochs=10, probe=x, score=lambda: minus_error(output(model, x), y))
