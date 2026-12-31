"""Why doesn't loss go down during Neural Net training?

library  Keras
symptom  the loss is about 18,000,000,000,000,000 and does not go down
kind     labels
defect   the target is the revenue of a movie in dollars, and only the inputs are scaled
fix      a StandardScaler for the target too
data     stand-in, 1,500 generated movies with budget, popularity, runtime and revenue in raw units
"""
from sklearn.preprocessing import StandardScaler

from realbugs.kit import *


def movies(rng, count):
    fame = rng.normal(size=count)
    budget = np.exp(16.5 + fame + rng.normal(0, 0.6, count)) * (rng.random(count) > 0.27)
    popularity = np.exp(1.7 + 0.5 * fame + rng.normal(0, 0.5, count))
    revenue = (2 * budget + 3e6 * popularity) * np.exp(rng.normal(0, 0.5, count))
    return np.stack([budget, popularity, rng.normal(108, 22, count)], axis=1), revenue.reshape(-1, 1)


def program(fixed, run):
    rng = np.random.default_rng(0)
    (x, y), (xv, yv) = movies(rng, 1500), movies(rng, 500)
    inputs, target = StandardScaler().fit(x), StandardScaler().fit(y)
    x, xv = inputs.transform(x), inputs.transform(xv)
    model = Sequential()
    model.add(Input(shape=(3,)))
    model.add(layers.Dense(13, kernel_initializer="random_normal", activation="relu"))
    model.add(layers.Dense(1, kernel_initializer="random_normal"))
    model.compile(loss="mean_squared_error", optimizer="adam")

    def score():
        """The error in dollars for both versions."""
        out = output(model, xv)
        return minus_error(target.inverse_transform(out) if fixed else out, yv)

    run.fit(model, x, target.transform(y) if fixed else y, epochs=10, batch_size=5, probe=xv, score=score)
