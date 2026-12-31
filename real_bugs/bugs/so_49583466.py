"""Neural network sine approximation

library  Keras
symptom  all predictions are around 0
kind     hidden activation
defect   sigmoid layers with small uniform start weights, plain SGD, and only 2 epochs
fix      relu layers with the default start weights, Adam, and 100 epochs
data     same, 5,000 points of a sine, with 50 epochs instead of 100 for the fix
"""
from realbugs.kit import *


def scaled(values, low, high):
    return ((values - low) / (high - low)).astype(np.float32).reshape(-1, 1)


def program(fixed, run):
    x = np.sort(np.random.default_rng(0).uniform(-10, 10, 5000))
    y = np.sin(x)
    xv = np.linspace(-10, 10, 100)
    yv = scaled(np.sin(xv), y.min(), y.max())
    x, xv, y = scaled(x, x.min(), x.max()), scaled(xv, -10, 10), scaled(y, y.min(), y.max())
    activation, start = ("relu", "glorot_uniform") if fixed else ("sigmoid", "random_uniform")
    model = Sequential([
        Input((1,)),
        layers.Dense(units=20, activation=activation, kernel_initializer=start),
        layers.Dense(units=20, activation=activation, kernel_initializer=start),
        layers.Dense(units=20, activation=activation, kernel_initializer=start),
        layers.Dense(units=1),
    ])
    model.compile(loss="mean_squared_error", optimizer="adam" if fixed else "sgd")
    run.watch(model, xv, lambda: minus_error(output(model, xv), yv))
    for epoch in run.epochs(10):
        if fixed:
            model.fit(x, y, epochs=5, batch_size=32, verbose=0, callbacks=[run.batches()])
        else:  # five recorded epochs hold one epoch of the post
            model.fit(x[epoch % 5::5], y[epoch % 5::5], batch_size=32, verbose=0, callbacks=[run.batches()])
