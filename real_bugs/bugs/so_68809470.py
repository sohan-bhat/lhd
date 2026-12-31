"""Kaggle Titanic-Machine Learning From Disaster with TensorFlow: Model Training unable to get loss values

library  Keras
symptom  the loss is nan in all 25 epochs
kind     other
defect   the column with the age has empty values
fix      the rows without an age are removed
data     stand-in, 712 generated passengers with the five columns, and 900 steps, because 75 steps teach little
"""
from realbugs.kit import *


def passengers(count):
    """Class, sex, age, siblings and parents as in the Titanic table, where every fifth age is empty."""
    rng = np.random.default_rng(0)
    place, man = rng.choice([1, 2, 3], count, p=[0.24, 0.21, 0.55]), rng.random(count) < 0.65
    age = rng.normal(43 - 6 * place, 13).clip(1, 80).round()
    siblings, parents = rng.poisson(0.5, count), rng.poisson(0.4, count)
    chance = 1 / (1 + np.exp(-1.2 + 2.6 * man + 1.1 * (place - 2.3) + 0.035 * (age - 30) + 0.3 * siblings))
    survived = (rng.random(count) < chance).astype(np.float32)
    age[rng.random(count) < 0.2] = np.nan
    return np.column_stack([place, man, age, siblings, parents]), survived


def program(fixed, run):
    (x, y), (xv, yv) = split(*passengers(1712), 1000 / 1712)
    known = ~np.isnan(xv[:, 2])
    xv, yv = xv[known], yv[known]
    if fixed:
        known = ~np.isnan(x[:, 2])
        x, y = x[known], y[known]
    low, high = np.nanmin(x, axis=0), np.nanmax(x, axis=0)
    x, xv = [(a - low) / (high - low) for a in (x, xv)]
    model = Sequential([
        Input((5,)),
        layers.Dense(6, activation="relu"),
        layers.Dense(4, activation="relu"),
        layers.Dense(2, activation="relu"),
        layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(loss="binary_crossentropy", optimizer="adam")
    run.watch(model, xv, lambda: binary_accuracy(output(model, xv), yv))
    for epoch in run.epochs(15):
        model.fit(x, y[:, None], epochs=20, batch_size=256, verbose=0, callbacks=[run.batches()])
