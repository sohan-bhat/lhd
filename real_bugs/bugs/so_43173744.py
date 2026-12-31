"""Keras multi-class prediction output is limited to one class

library  Keras
symptom  all predictions are the most frequent class, and the training accuracy is 54 percent
kind     loss
defect   the loss has no class weights for five classes with shares from 5.4 to 45.7 percent
fix      class weights of 1 divided by the share of each class
data     stand-in, 8,000 rows of 20 features with the class shares of the post and much overlap
"""
from realbugs.kit import *

SHARES = [0.056, 0.077, 0.356, 0.457, 0.054]


def samples():
    """The training rows, and held-out rows with 400 rows of each class."""
    rng = np.random.default_rng(0)
    centers = rng.normal(size=(5, 20)) * 0.15
    y, yv = rng.choice(5, 8000, p=SHARES), np.repeat(np.arange(5), 400)
    x, xv = [(centers[k] + rng.normal(size=(len(k), 20))).astype(np.float32) for k in (y, yv)]
    return (x, y), (xv, yv)


def program(fixed, run):
    (x, y), (xv, yv) = samples()
    model = Sequential([
        Input((20,)),
        layers.Dense(40, activation="relu"),
        layers.Dropout(0.2),
        layers.Dense(10, activation="relu"),
        layers.Dense(5, activation="softmax"),
    ])
    model.compile(loss="categorical_crossentropy", optimizer="rmsprop")
    weights = {k: 1 / share for k, share in enumerate(SHARES)} if fixed else None
    run.fit(model, x, one_hot(y, 5), epochs=15, class_weight=weights, probe=xv,
            score=lambda: accuracy(output(model, xv), yv))
