"""Why am I getting a constant loss and accuracy?

library  Keras
symptom  the loss has the same value in every epoch
kind     last activation
defect   a softmax on a single output is always 1
fix      a linear last layer
data     stand-in, 10,000 generated sales with shop, item and price, and with the number of sold items as target
"""
from sklearn.preprocessing import StandardScaler

from realbugs.kit import *


def sales(rng, count):
    """Mostly one sold item, and more for a low price."""
    price = rng.lognormal(6, 0.8, count)
    x = np.stack([rng.integers(0, 60, count), rng.integers(0, 22170, count), price], axis=1)
    return x, 1 + rng.poisson(np.exp(5.7 - np.log(price))).reshape(-1, 1)


def program(fixed, run):
    rng = np.random.default_rng(0)
    (x, y), (xv, yv) = sales(rng, 10000), sales(rng, 2000)
    sc = StandardScaler().fit(x)
    x, xv = sc.transform(x), sc.transform(xv)
    model = Sequential()
    model.add(Input(shape=(3,)))
    for units in (120, 60, 30, 15):
        model.add(layers.Dense(units, activation="relu"))
    model.add(layers.Dense(1, activation="linear" if fixed else "softmax"))
    model.compile(optimizer="adam", loss="mse")
    run.fit(model, x, y, batch_size=100, epochs=20, probe=xv, score=lambda: minus_error(output(model, xv), yv))
