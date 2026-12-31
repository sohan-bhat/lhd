"""Keras model producing same output

library  Keras
symptom  the output is always 1 and the accuracy is 75 percent
kind     last activation
defect   a softmax on a single output, and 75 percent of the rows in one class
fix      a sigmoid output, and rows of the smaller class repeated until both classes are equal
data     stand-in, 156 rows with 22 raw columns in the units of the Parkinson voice data
"""
from realbugs.kit import *

MEAN = np.array([154, 197, 116, 0.0062, 0.000044, 0.0033, 0.0034, 0.0099, 0.0297, 0.282, 0.0157,
                 0.0179, 0.0241, 0.047, 0.0248, 21.9, 0.499, 0.718, -5.68, 0.227, 2.38, 0.207])
SPREAD = np.array([41, 91, 43, 0.0048, 0.000035, 0.003, 0.0028, 0.0089, 0.0189, 0.195, 0.0102,
                   0.012, 0.0169, 0.0305, 0.0404, 4.4, 0.104, 0.055, 1.09, 0.083, 0.383, 0.09])
SIDE = np.where(np.isin(np.arange(22), [0, 1, 2, 15]), -1, 1)


def voices(rng, y):
    """Rows in which the two classes are 0.8 standard deviations apart in every column."""
    noise = rng.normal(size=(len(y), 22))
    return (MEAN + SPREAD * (noise + 0.8 * SIDE * (y[:, None] - 0.75))).astype(np.float32)


def program(fixed, run):
    rng = np.random.default_rng(0)
    y, yv = np.repeat([1, 0], [117, 39]), np.tile([1, 0], 500)
    x, xv = voices(rng, y), voices(rng, yv)
    if fixed:
        extra = rng.integers(117, 156, 78)
        x, y = np.concatenate([x, x[extra]]), np.concatenate([y, y[extra]])
    model = Sequential([
        Input(shape=(22,)),
        layers.Dense(48, activation="relu"),
        layers.Dropout(0.5),
        layers.Dense(1, activation="sigmoid" if fixed else "softmax"),
    ])
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=0.0001), loss="binary_crossentropy")
    run.fit(model, x, y, epochs=20, batch_size=5, probe=xv, score=lambda: binary_accuracy(output(model, xv), yv))
