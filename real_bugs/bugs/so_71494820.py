"""training loss is Nan - but trainning data is all in range without null

library  Keras, TensorFlow 2
symptom  the loss is nan in every epoch and the accuracy stays at 0.5417
kind     other
defect   one new input column has infinite values in some rows
fix      the rows with infinite values are removed from the table
data     stand-in, 730 generated rows with 48 columns from -1 to 1, and two classes
scale    windows of 20 rows instead of 160
"""
from realbugs.kit import *


def rows(count):
    """48 columns that follow one slow signal, and the sign of the signal as the class."""
    rng = np.random.default_rng(0)
    signal = series(count)
    x = signal[:, None] * rng.uniform(-0.5, 0.5, 48) + rng.normal(0, 0.2, (count, 48))
    return x.clip(-1, 1).astype(np.float32), (signal > 0).astype(np.float32)


def lookback(x, y, win):
    starts = np.arange(len(x) - win + 1)
    return x[starts[:, None] + np.arange(win)], y[win - 1:, None]


def program(fixed, run):
    x, y = rows(1080)
    (x, y), held_out = (x[:730], y[:730]), (x[730:], y[730:])
    x[[90, 250, 251, 430, 610], 47] = [np.inf, np.inf, -np.inf, np.inf, -np.inf]
    if fixed:
        finite = np.isfinite(x[:, 47])
        x, y = x[finite], y[finite]
    (x, y), (xv, yv) = lookback(x, y, 20), lookback(*held_out, 20)
    model = Sequential([
        Input((20, 48)),
        layers.LSTM(128, activation="relu", return_sequences=True),
        layers.Dropout(0.1),
        layers.LSTM(64, activation="relu", return_sequences=True),
        layers.Dropout(0.2),
        layers.LSTM(32),
        layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(optimizer="adam", loss="binary_crossentropy")
    run.fit(model, x, y, epochs=10, shuffle=False, probe=xv, score=lambda: binary_accuracy(output(model, xv), yv))
