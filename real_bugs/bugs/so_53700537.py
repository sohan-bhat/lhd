"""Keras Conv1D on ECG Signal

library  Keras
symptom  all predictions are the same class, and this class changes with every run
kind     last activation
defect   a relu on the last layer for three classes
fix      a softmax on the last layer
data     stand-in, 130 generated ECG signals of 1,000 points from three leads
"""
from realbugs.kit import *

# The place, the width and the height of the waves around each heart beat, for each of the three leads
LEADS = [
    [(-35, 8, 0.1), (0, 4, 0.5), (55, 14, 0.3)],
    [(-35, 8, 0.2), (0, 4, 1.2), (55, 14, 0.2)],
    [(-35, 8, 0.1), (0, 4, 0.2), (8, 4, -0.8), (55, 14, 0.1)],
]


def signals(rng, waves, count):
    x = rng.normal(0, 0.03, (count, 1000))
    points = np.arange(1000)
    for row in x:
        for beat in np.arange(rng.uniform(-200, 0), 1100, rng.uniform(150, 220)):
            for place, width, height in waves:
                row += height * rng.normal(1, 0.1) * np.exp(-((points - beat - place) / width) ** 2 / 2)
    return x


def program(fixed, run):
    rng = np.random.default_rng(0)
    data = keras.utils.normalize(np.concatenate([signals(rng, waves, 90) for waves in LEADS]))
    order = rng.permutation(270)
    data, y = data[order].reshape(-1, 1000, 1).astype(np.float32), one_hot(order // 90, 3)
    x, y, xv, yv = data[:130], y[:130], data[130:], y[130:]
    model = Sequential([
        Input(shape=(1000, 1)),
        layers.Conv1D(20, 20, activation="relu"),
        layers.MaxPooling1D(3),
        layers.Conv1D(20, 10, activation="relu"),
        layers.MaxPooling1D(3),
        layers.Conv1D(20, 10, activation="relu"),
        layers.GlobalAveragePooling1D(),
        layers.Dense(3, activation="softmax" if fixed else "relu", use_bias=False),
    ])
    model.compile(optimizer="adam", loss="categorical_crossentropy")
    run.watch(model, xv, lambda: accuracy(output(model, xv), yv))
    for epoch in run.epochs(15):
        model.fit(x, y, epochs=6, verbose=0, callbacks=[run.batches()])
