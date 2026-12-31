"""How to improve neural network through dropout layers?

library  Keras
symptom  accuracy of 50 percent
kind     input scale
defect   the results of the scaler are not saved, so the network gets the raw columns
fix      the scaled columns are saved and go into the network
data     stand-in, 1,025 generated patients with the eight columns of the post in the usual units, and 75 epochs
"""
from sklearn.preprocessing import StandardScaler

from realbugs.kit import *


def patients(count=1025):
    """Rows of age, sex, cp, trestbps, chol, fbs, restecg and thalach, and a target that follows from seven columns."""
    rng = np.random.default_rng(0)
    x = np.stack([
        rng.normal(54, 9, count).round(),
        rng.random(count) < 0.7,
        rng.choice(4, count, p=[0.48, 0.16, 0.28, 0.08]),
        rng.normal(131, 17, count).round(),
        rng.normal(246, 51, count).round(),
        rng.random(count) < 0.15,
        rng.choice(3, count, p=[0.48, 0.5, 0.02]),
        rng.normal(149, 23, count).round(),
    ], axis=1)
    weights = np.array([-0.3, -1, 1.2, -0.3, -0.3, 0, 0.3, 0.6])
    value = (x - x.mean(axis=0)) / x.std(axis=0) @ weights + rng.normal(0, 0.3, count)
    return x, (value > np.median(value)).astype(np.float32)


def program(fixed, run):
    (x, y), (xv, yv) = split(*patients(), 0.3)
    scaler = StandardScaler()
    scaled, scaled_v = scaler.fit_transform(x), scaler.transform(xv)
    if fixed:
        x, xv = scaled, scaled_v
    model = Sequential([
        Input((8,)),
        layers.Dense(30, activation="relu"),
        layers.Dropout(0.2),
        layers.Dense(15, activation="relu"),
        layers.Dropout(0.2),
        layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(optimizer="adam", loss="binary_crossentropy")
    run.watch(model, xv, lambda: binary_accuracy(output(model, xv), yv))
    for epoch in run.epochs(15):
        model.fit(x, y[:, None], epochs=5, batch_size=32, verbose=0, callbacks=[run.batches()])
