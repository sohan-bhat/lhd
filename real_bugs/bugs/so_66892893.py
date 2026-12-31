"""Keras, simple CNN with binary classification doesn't converge — minimal example (from DeepLizard)

library  Keras
symptom  the accuracy stays at 50 percent all the time
kind     data order
defect   the samples and the labels are shuffled separately, so most labels belong to another sample
fix      each sample is shuffled together with the label
data     same, 2,100 random ages from 13 to 100 with the labels of the post, of which 5 percent are unusual
"""
from sklearn.preprocessing import MinMaxScaler

from realbugs.kit import *


def people(rng, unusual, usual):
    """A younger and an older person in turn. Mostly the older one has the label 1."""
    count = unusual + usual
    ages = np.stack([rng.integers(13, 65, count), rng.integers(65, 101, count)], axis=1)
    labels = np.where(np.arange(count)[:, None] < unusual, [1, 0], [0, 1])
    return ages.reshape(-1, 1), labels.ravel()


def program(fixed, run):
    rng = np.random.default_rng(0)
    (x, y), (xv, yv) = people(rng, 50, 1000), people(rng, 25, 500)
    order = rng.permutation(len(x))
    x, y = x[order], y[order if fixed else rng.permutation(len(y))]
    scaler = MinMaxScaler(feature_range=(0, 1))
    x, xv = scaler.fit_transform(x), scaler.transform(xv)
    model = Sequential([
        Input(shape=(1,)),
        layers.Dense(16, activation="relu"),
        layers.Dense(32, activation="relu"),
        layers.Dense(2, activation="softmax"),
    ])
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=0.0001), loss="sparse_categorical_crossentropy")
    # With the bug, both outputs stay near 0.5 and the larger one is chance, so the score uses the probability.
    run.fit(model, x, y, epochs=10, batch_size=5, probe=xv, score=lambda: minus_error(output(model, xv)[:, 1], yv))
