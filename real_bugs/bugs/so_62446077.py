"""0 accuracy with LSTM

library  Keras, TensorFlow 2
symptom  an accuracy of 0
kind     labels
defect   labels of -1 and 1 for a sigmoid output with binary_crossentropy
fix      every label of -1 is replaced with 0
data     stand-in, 1,500 windows of 30 generated values, where 70 of 100 labels follow the last ten values
scale    62 and 129 units for 124 and 258
"""
from realbugs.kit import *


def market(days):
    """Closing values around 1, and a label of 1 when the last ten values are high, wrong in 30 of 100 cases."""
    rng = np.random.default_rng(0)
    close, bins = np.ones(days), np.ones(days)
    for day in range(1, days):
        close[day] = 1 + 0.9 * (close[day - 1] - 1) + rng.normal(0, 0.44)
    for day in range(10, days):
        high = close[day - 10:day].mean() > 1
        bins[day] = 1 if high == (rng.random() < 0.7) else -1
    return close, bins


def program(fixed, run):
    close, bins = market(2030)
    x = np.lib.stride_tricks.sliding_window_view(close, 30)[:-1, :, None].astype(np.float32)
    y = bins[30:, None]
    if fixed:
        y = np.where(y == -1, 0, y)
    x, y, xv, yv = x[:1500], y[:1500], x[1500:], y[1500:]
    model = Sequential([
        Input(shape=(None, 1)),
        layers.LSTM(62, return_sequences=True),
        layers.LSTM(129),
        layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(loss="binary_crossentropy", optimizer="adam")
    run.fit(model, x, y, epochs=10, batch_size=128, probe=xv, score=lambda: binary_accuracy(output(model, xv), yv))
