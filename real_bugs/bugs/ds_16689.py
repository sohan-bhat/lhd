"""Keras: X and Y are the same, yet validation accuracy is 50%, what is wrong?

library  Keras
symptom  the accuracy stays at 0.50 and the loss at 0.693 for 10 epochs, although X and Y are the same
kind     start weights
defect   uniform start weights near zero for a single ReLU unit, which can stay at zero for every row
fix      start weights of 1 for the ReLU layer
data     same, 5,000 of the 100,000 random zeros and ones
"""
from realbugs.kit import *


def program(fixed, run):
    X = np.random.default_rng(0).integers(0, 2, 5000)[:, None].astype(np.float32)
    x, xv = X[:3500], X[3500:]
    model = Sequential([
        Input(shape=(1,)),
        layers.Dense(1, kernel_initializer="ones" if fixed else "uniform", activation="relu"),
        layers.Dense(1, kernel_initializer="uniform", activation="sigmoid"),
    ])
    model.compile(loss="binary_crossentropy", optimizer="adam")
    run.fit(model, x, x, epochs=10, batch_size=10, probe=xv, score=lambda: binary_accuracy(output(model, xv), xv))
