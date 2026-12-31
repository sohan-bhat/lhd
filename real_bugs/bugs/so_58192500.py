"""Keras trained regression model predicts same output for all set of test features

library  Keras
symptom  the prediction is 3.97 for every row of the test data
kind     start weights
defect   all weights of the first layer start at zero, so the output is the same for every input
fix      the default start weights of Keras in all layers
data     stand-in, 10,000 generated ratings with a movie number, a user number and 1,584 tag columns
"""
from realbugs.kit import *


def ratings():
    """A rating from 0.5 to 5 for every pair of 100 users and 100 movies, where each movie has 3 tags."""
    rng = np.random.default_rng(0)
    user, movie = np.divmod(np.arange(10000), 100)
    tag = rng.permutation(1584)[:300].reshape(100, 3)[movie, rng.integers(0, 3, 10000)]
    stars = rng.uniform(3, 5, 100)[movie] + rng.normal(0, 0.5, 10000)
    x = np.column_stack([movie + 1, user + 1, one_hot(tag, 1584)])
    return split(x, np.clip(np.round(stars * 2) / 2, 0.5, 5))


def program(fixed, run):
    (x, y), (xv, yv) = ratings()
    zero, normal = ({}, {}) if fixed else ({"kernel_initializer": "zeros"}, {"kernel_initializer": "random_normal"})
    model = Sequential([
        Input((1586,)),
        layers.Dense(13, activation="relu", **zero),
        layers.Dense(6, activation="relu", **normal),
        layers.Dense(1, activation="linear", **normal),
    ])
    model.compile(loss="mean_squared_error", optimizer=keras.optimizers.Adam(learning_rate=0.001))
    x, y = np.tile(x, (2, 1)), np.tile(y, 2)  # two passes over the rows in each epoch
    run.fit(model, x, y, epochs=10, batch_size=30, probe=xv, score=lambda: minus_error(output(model, xv), yv))
