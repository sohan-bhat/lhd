"""Keras MLP classifier not learning

library  Keras
symptom  the loss and the accuracy stay the same after a few epochs
kind     input scale
defect   the number columns keep raw units such as meters and seconds, and the output has a sigmoid
fix      the number columns go through StandardScaler, and the output is linear
data     stand-in, 6,000 generated game rows of 24 number columns and 16 match types with a place from 0 to 1
"""
from sklearn.preprocessing import StandardScaler

from realbugs.kit import *


def players():
    """Rows in the units of the game of the post, where a better place comes with more boosts and a longer walk."""
    rng = np.random.default_rng(0)
    n = 7500
    place = rng.uniform(0, 1, n)
    skill = np.clip(place + rng.normal(0, 0.1, n), 0, 1)
    kills = rng.poisson(2 * skill ** 2)
    most = rng.integers(25, 100, n)
    ranked = rng.random(n) < 0.6
    numbers = np.column_stack([
        rng.poisson([0.2, 0.6, 0.2, 0.01, 0.02, 0.01], (n, 6)),
        rng.poisson(3 * skill ** 2), rng.poisson(3 * skill), rng.poisson(1 + 5 * skill),
        kills, np.minimum(kills, 1), rng.binomial(kills, 0.25),
        100 * kills + rng.exponential(40, n), kills * rng.exponential(30, n),
        np.clip(100 * (1 - skill), 1, 100), rng.choice([1400, 1850], n) + rng.normal(0, 60, n),
        most, most - rng.integers(0, 4, n),
        np.where(ranked, rng.normal(1500, 100, n), -1),
        np.where(ranked, 0, rng.normal(1200, 150, n)), np.where(ranked, 0, rng.normal(1500, 50, n)),
        rng.gamma(4, 600 * skill + 1), (rng.random(n) < 0.3) * rng.exponential(2000, n),
        (rng.random(n) < 0.07) * rng.exponential(60, n),
    ])
    return split(np.hstack([numbers, one_hot(rng.integers(0, 16, n), 16)]), place, 0.2)


def program(fixed, run):
    (x, y), (xv, yv) = players()
    if fixed:
        scaler = StandardScaler().fit(x[:, :24])
        x[:, :24], xv[:, :24] = scaler.transform(x[:, :24]), scaler.transform(xv[:, :24])
    model = Sequential([
        Input((40,)),
        layers.Dense(40, activation="relu"),
        layers.Dense(1, activation="linear" if fixed else "sigmoid"),
    ])
    model.compile(loss="mean_squared_error", optimizer="adam")
    run.fit(model, x, y, epochs=15, batch_size=20, probe=xv, score=lambda: minus_error(output(model, xv), yv))
