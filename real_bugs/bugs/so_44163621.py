"""Keras classification model

library  Keras
symptom  many models were tried and none gives a good result
kind     loss
defect   categorical_crossentropy for samples that belong to several classes
fix      binary_crossentropy with the sigmoid outputs
data     stand-in, 2,000 generated optical spectra with 167 points, each a mixture of 1 to 4 of 11 substances
"""
from realbugs.kit import *


def spectra(rng, lines, count):
    """Each substance has three peaks, and a mixture is the weighted sum of the substances with some noise."""
    places = rng.random((count, 11)).argsort(axis=1).argsort(axis=1)
    y = (places < rng.integers(1, 5, (count, 1))).astype(np.float32)
    x = (y * rng.uniform(0.4, 1, y.shape)) @ lines + rng.normal(0, 0.02, (count, 167))
    return x.astype(np.float32), y


def program(fixed, run):
    rng = np.random.default_rng(0)
    centers, widths = rng.uniform(0, 167, (11, 3, 1)), rng.uniform(3, 12, (11, 3, 1))
    lines = np.exp(-((np.arange(167) - centers) / widths) ** 2 / 2).sum(axis=1)
    (x, y), (xv, yv) = spectra(rng, lines, 2000), spectra(rng, lines, 500)
    model = Sequential([
        Input((167,)),
        layers.Dense(64),
        layers.Dense(32),
        layers.Dense(11),
        layers.Activation("sigmoid"),
    ])
    model.compile(loss="binary_crossentropy" if fixed else "categorical_crossentropy", optimizer="rmsprop")
    run.fit(model, x, y, epochs=15, probe=xv, score=lambda: binary_accuracy(output(model, xv), yv))
