"""Linear regression getting NaN for loss

library  Keras
symptom  the loss is nan from the first of 10 epochs
kind     input scale
defect   raw columns of very different sizes go into SGD with a learning rate of 0.01
fix      columns are scaled with StandardScaler, with Adam, batches of 64 and 100 epochs
data     stand-in, 1,503 generated airfoil rows with the units and the ranges of the real table
"""
from sklearn.preprocessing import StandardScaler

from realbugs.kit import *


def airfoil():
    rng = np.random.default_rng(0)
    frequency = 10 ** rng.uniform(2.3, 4.3, 1503)
    angle = rng.uniform(0, 22.2, 1503)
    chord = rng.uniform(0.0254, 0.3048, 1503)
    velocity = rng.uniform(31.7, 71.3, 1503)
    thickness = rng.uniform(0.0004, 0.0584, 1503)
    sound = 128 - 9 * np.log10(frequency / 1500) ** 2 - 0.4 * angle - 20 * chord + 0.1 * velocity
    x = np.column_stack([frequency, angle, chord, velocity, thickness])
    return x, sound - 50 * thickness + rng.normal(0, 2, 1503)


def program(fixed, run):
    (x, y), (xv, yv) = split(*airfoil(), 0.2)
    if fixed:
        x, xv = StandardScaler().fit_transform(x), StandardScaler().fit_transform(xv)
    model = Sequential([
        Input((5,)),
        layers.Dense(20, activation="relu"),
        layers.Dense(20, activation="relu"),
        layers.Dense(1),
    ])
    optimizer = keras.optimizers.Adam() if fixed else keras.optimizers.SGD(learning_rate=0.01)
    model.compile(loss="mean_squared_error", optimizer=optimizer)
    run.watch(model, xv, lambda: minus_error(output(model, xv), yv))
    for epoch in run.epochs(10):
        model.fit(x, y, epochs=10 if fixed else 1, batch_size=64 if fixed else 32, verbose=0, callbacks=[run.batches()])
