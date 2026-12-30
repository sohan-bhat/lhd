"""Implementing linear regression using keras resulting nan loss

library  Keras
symptom  the loss is nan
kind     input scale
defect   inputs from 1 to 100 make the squared error grow without end with SGD
fix      the inputs are divided by 100
data     same, 1,000 generated points of y = 3x + 1 with noise
"""
from realbugs.kit import *


def program(fixed, run):
    x = np.linspace(1, 100, 1000)
    y = 3 * x + 1 + np.random.default_rng(0).normal(size=x.shape)
    if fixed:
        x = x / 100
    (x, y), (xv, yv) = split(x.reshape(-1, 1), y)
    model = Sequential([Input((1,)), layers.Dense(1), layers.Activation("linear")])
    model.compile(loss="mse", optimizer=keras.optimizers.SGD(learning_rate=0.01))
    run.fit(model, x, y, epochs=20, batch_size=100, probe=xv, score=lambda: minus_error(output(model, xv), yv))
