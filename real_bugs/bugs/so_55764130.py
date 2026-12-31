"""Keras custom loss with one of the features used and a condition

library  Keras
symptom  the loss is nan
kind     loss
defect   the loss takes the log of a count of 0, and compares every row of a batch with every other row
fix      0 in place of the log of 0, one value for each row, and no rows where the feature D is 0
data     stand-in, 7,500 generated contracts with 26 columns, where three of four have a count of 0
"""
from realbugs.kit import *

ops = keras.ops


def custom_loss(data, y_pred):
    y_true, d = data[:, 0], data[:, 1:]
    mask = ops.cast(ops.equal(y_true, 0), "float32")
    return mask * (2 * d * y_pred) + (1 - mask) * 2 * d * (y_true * ops.log(y_true) - y_true * ops.log(y_pred) - y_true + y_pred)


def custom_loss3(data, y_pred):
    y_true, d = data[:, 0], data[:, 1]
    ln_true = ops.where(ops.equal(y_true, 0), ops.zeros_like(y_true), ops.log(y_true))
    ln_pred = ops.where(ops.equal(y_pred, 0), ops.zeros_like(y_pred), ops.log(y_pred))
    return 2 * d * (y_true * ln_true - y_true * ln_pred[:, 0] - y_true + y_pred[:, 0])


def contracts(count):
    """26 columns, the number of rare events, and the feature D, here the years of a contract."""
    rng = np.random.default_rng(0)
    x, w = rng.normal(size=(count, 26)), rng.normal(size=26)
    y = rng.poisson(0.2 * np.exp(x @ w * 0.9 / np.linalg.norm(w)))
    d = np.where(rng.random(count) < 0.01, 0, rng.uniform(0.05, 1, count))
    return x, np.stack([y, d], axis=1)


def program(fixed, run):
    (x, y), (xv, yv) = split(*contracts(10000))
    if fixed:
        x, y = x[y[:, 1] > 0], y[y[:, 1] > 0]
    model = Sequential([
        Input(shape=(26,)),
        layers.Dense(5, activation="relu"),
        layers.Dense(1, activation="exponential"),
    ])
    model.compile(loss=custom_loss3 if fixed else custom_loss, optimizer="rmsprop")
    run.fit(model, x, y, epochs=10, batch_size=32, probe=xv, score=lambda: minus_error(output(model, xv), yv[:, 0]))
