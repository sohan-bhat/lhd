"""Loss is Nan even with clipvalue set and Adam optimizer

library  Keras
symptom  the loss and the validation loss are nan in every epoch, also with a clipvalue of 1
kind     other
defect   rows with missing values stay in the table, because the result of dropna is not saved
fix      the result of dropna is saved, so these rows are gone
data     stand-in, 3,000 generated rows with 85 columns from 0 to 1, of which 1 percent miss a value
"""
from realbugs.kit import *


def loans(rng, count):
    """12 numbers and 73 dummy columns, and a 1 for the 80 percent of the loans that are paid."""
    x = np.hstack([rng.random((count, 12)), np.eye(74)[rng.integers(0, 74, count)][:, 1:]])
    value = x @ np.random.default_rng(1).normal(size=85) + rng.normal(0, 0.2, count)
    return x.astype(np.float32), (value > np.quantile(value, 0.2)).astype(int)


def program(fixed, run):
    rng = np.random.default_rng(0)
    (x, y), (xv, yv) = loans(rng, 3000), loans(rng, 1000)
    x[rng.random(3000) < 0.01, 10] = np.nan
    if fixed:
        kept = ~np.isnan(x).any(axis=1)
        x, y = x[kept], y[kept]
    model = Sequential([Input(shape=(85,))])
    for units in (85, 42, 42):
        model.add(layers.Dense(units, activation="relu"))
        model.add(layers.Dropout(0.2))
    model.add(layers.Dense(1, activation="sigmoid"))
    model.compile(loss="binary_crossentropy", optimizer=keras.optimizers.Adam(clipvalue=1))
    run.fit(model, x, y, epochs=15, probe=xv, score=lambda: binary_accuracy(output(model, xv), yv))
