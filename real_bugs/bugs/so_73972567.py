"""LSTM train data resample

library  Keras
symptom  the loss is nan, and the accuracy drops to 0.44 and the validation accuracy to 0.35
kind     other
defect   the resampled prices hold empty rows
fix      dropna removes the empty rows
data     stand-in, 7 weeks of generated hourly prices near 1.3 with empty weekends, in windows of 50 hours
"""
from realbugs.kit import *


def candles(hours):
    """Open, high, low and close of each hour, with empty rows at the weekend, as resample('1H') gives."""
    rng = np.random.default_rng(0)
    close = 1.3 + np.cumsum(rng.normal(0, 0.001, hours))
    start = np.concatenate([[1.3], close[:-1]])
    high = np.maximum(start, close) + np.abs(rng.normal(0, 0.0005, hours))
    low = np.minimum(start, close) - np.abs(rng.normal(0, 0.0005, hours))
    data = np.stack([start, high, low, close], axis=1)
    data[np.arange(hours) % 168 >= 120] = np.nan
    return data


def program(fixed, run):
    data = candles(7 * 168)
    (x, y), (xv, yv) = windows(data[~np.isnan(data).any(axis=1)], 50, test=0.3)
    if not fixed:
        (x, y), _ = windows(data, 50, test=0.3)
    model = Sequential([
        Input(shape=(50, 4)),
        layers.LSTM(50, return_sequences=True),
        layers.Dropout(0.2),
        layers.LSTM(50, return_sequences=True),
        layers.Dropout(0.2),
        layers.LSTM(50),
        layers.Dropout(0.2),
        layers.Dense(4),
    ])
    model.compile(optimizer="adam", loss="mean_squared_error")
    run.fit(model, x, y, epochs=10, batch_size=32, probe=xv, score=lambda: minus_error(output(model, xv), yv))
