"""Epochs loss is coming as NaN

library  Keras
symptom  the loss of every epoch is nan
kind     other
defect   one more row in the file holds a single cell, so the medians fill the inputs and the label is nan
fix      this row is deleted
data     stand-in, 300 generated patients with the 17 columns of the post, of which 62 percent are ill
"""
from realbugs.kit import *

# Mean and spread for ill and for healthy patients, in the units of the post, from the age to the hemoglobin
NUMBERS = np.array([
    [54, 17, 46, 15], [80, 15, 71, 8], [1.7, 1.3, 0, 0], [175, 90, 108, 18], [72, 58, 33, 11],
    [4.4, 3, 0.9, 0.3], [134, 8, 142, 5], [4.9, 1, 4.3, 0.6], [10.6, 2.2, 15.2, 1.3],
])
# Share of a 1 for ill and for healthy patients in the columns with two answers
ANSWERS = np.array([[0.8, 1], [0.1, 0], [0.6, 0], [0.55, 0], [0.15, 0], [0.7, 1], [0.3, 0], [0.25, 0]])


def patients():
    rng = np.random.default_rng(0)
    ill = np.arange(400) < 250
    mean = np.where(ill, NUMBERS[:, :1], NUMBERS[:, 2:3])
    spread = np.where(ill, NUMBERS[:, 1:2], NUMBERS[:, 3:])
    answers = rng.random((8, 400)) < np.where(ill, ANSWERS[:, :1], ANSWERS[:, 1:])
    return split(np.vstack([np.clip(rng.normal(mean, spread), 0, None), answers]).T, ill.astype(np.float32))


def program(fixed, run):
    (x, y), (xv, yv) = patients()
    if not fixed:
        x, y = np.vstack([x, np.median(x, axis=0)]), np.append(y, np.nan)
    model = Sequential([Input(shape=(17,))])
    for units in (150, 100, 50, 10, 5):
        model.add(layers.Dense(units, activation="relu"))
    model.add(layers.Dense(1, activation="sigmoid"))
    model.compile(optimizer="adam", loss="binary_crossentropy")
    run.watch(model, xv, lambda: binary_accuracy(output(model, xv), yv))
    for epoch in run.epochs(10):
        model.fit(x, y, epochs=10, batch_size=128, verbose=0, callbacks=[run.batches()])
