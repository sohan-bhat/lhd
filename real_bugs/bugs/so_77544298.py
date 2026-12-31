"""MLP Loss calculated as NaN

library  Keras
symptom  the loss is nan from the first epoch on
kind     other
defect   the data holds nan values
fix      the rows with nan values are removed, and the inputs and the target are standardized
data     stand-in, 8,000 windows of 10 steps with the speed and the occupancy of a road
"""
from sklearn.preprocessing import StandardScaler

from realbugs.kit import *


def road(rng, steps):
    """The volume, the speed and the occupancy of a road for every 5 minutes."""
    load = 0.5 - 0.5 * np.cos(np.arange(steps) * 2 * np.pi / 288)
    volume = np.rint(30 + 220 * load + rng.normal(0, 15, steps)).clip(0)
    speed = 72 - 7 * load + rng.normal(0, 1, steps)
    occupancy = (0.5 + 4 * load + rng.normal(0, 0.4, steps)).clip(0)
    return np.stack([volume, speed, occupancy], 1)


def pairs(df):
    """Ten steps of the speed and the occupancy as one row, and the next volume."""
    return np.stack([df[i:i + 10, 1:].reshape(20) for i in range(len(df) - 10)]), df[10:, :1]


def program(fixed, run):
    rng = np.random.default_rng(0)
    df, held_out = road(rng, 8010), road(rng, 2010)
    df[rng.random(df.shape) < 0.002] = np.nan
    if fixed:
        df = df[~np.isnan(df).any(axis=1)]
    (x, y), (xv, yv) = pairs(df), pairs(held_out)
    if fixed:
        input_scaler, output_scaler = StandardScaler().fit(x), StandardScaler().fit(y)
        x, xv, y = input_scaler.transform(x), input_scaler.transform(xv), output_scaler.transform(y)
    model = Sequential([Input((20,)), layers.Dense(100, activation="relu"), layers.Dense(1)])
    model.compile(optimizer="adam", loss="mse")

    def score():
        out = output(model, xv)
        return minus_error(output_scaler.inverse_transform(out) if fixed else out, yv)

    run.fit(model, x, y, epochs=10, batch_size=32, probe=xv, score=score)
