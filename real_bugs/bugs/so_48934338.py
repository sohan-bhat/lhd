"""Non linear Regression: Why isn't the model learning?

library  Keras
symptom  after 1,000 epochs the predictions do not follow the curve of the data
kind     learning rate
defect   a learning rate of 0.1 for SGD is way too high
fix      a learning rate of 0.001
data     same, 50 points of the curve 5 times x squared with cubed noise, and the points between for the score
"""
from realbugs.kit import *


def program(fixed, run):
    X = np.arange(0.0, 5.0, 0.1, dtype="float32").reshape(-1, 1)
    y = 5 * np.power(X, 2) + np.power(np.random.default_rng(0).normal(size=(50, 1)), 3)
    xv = X + 0.05
    yv = 5 * np.power(xv, 2)
    model = Sequential([
        Input(shape=(1,)),
        layers.Dense(50, activation="relu"),
        layers.Dense(30, activation="relu", kernel_initializer="uniform"),
        layers.Dense(1, activation="linear"),
    ])
    model.compile(loss="mse", optimizer=keras.optimizers.SGD(learning_rate=0.001 if fixed else 0.1))
    run.watch(model, xv, lambda: minus_error(output(model, xv), yv))
    for epoch in run.epochs(10):
        model.fit(X, y, epochs=100, verbose=0, callbacks=[run.batches()])
