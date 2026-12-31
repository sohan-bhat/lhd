"""Limitation of Keras/Tensorflow for solving Linear Regression tasks

library  Keras
symptom  after 1,000 epochs the weights are 0.904 and 0.096 in place of 0.5 and 0.5
kind     data order
defect   each feature is sorted alone, so both features are nearly the same number and many weights fit
fix      the features are not sorted
data     same, the generator of the post with 10,000 rows, and new rows that are not sorted for the score
"""
from sklearn import preprocessing

from realbugs.kit import *


def rows(rng, count):
    return preprocessing.scale(rng.poisson(1000000, (count, 2)).astype(float))


def program(fixed, run):
    rng = np.random.default_rng(1443)
    x, xv = rows(rng, 10000), rows(rng, 1000)
    if not fixed:
        x = np.sort(x, axis=0)
    y, yv = [(a[:, 0] + a[:, 1]) / 2 for a in (x, xv)]
    model = Sequential([Input((2,)), layers.Dense(1)])
    model.compile(loss="mean_squared_error", optimizer="sgd")
    run.fit(model, x, y[:, None], epochs=15, batch_size=64, probe=xv, score=lambda: minus_error(output(model, xv), yv))
