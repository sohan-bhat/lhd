"""Neural network having suspiciously bad results

library  Keras
symptom  very bad results in 20 epochs, although the result always has the same value as the feature
kind     labels
defect   TimeseriesGenerator pairs each window with the result one step after the window
fix      the results are shifted by one step, so each window gets the result of the last step
data     same, a series of 0 and 1 where the result is the feature, with 1,000 windows for 5,990
"""
from realbugs.kit import *


def program(fixed, run):
    series = (np.random.default_rng(0).random(1510) < 0.7).astype(np.float32)
    x = np.stack([series[i - 10:i] for i in range(10, len(series))])[:, :, None]
    right = series[9:-1]
    y = right if fixed else series[10:]
    x, xv, y, yv = x[:1000], x[1000:], y[:1000], right[1000:]
    model = Sequential([
        Input((10, 1)),
        layers.Dense(100, activation="relu"),
        layers.Flatten(),
        layers.Dense(1000, activation="relu"),
        layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(loss="binary_crossentropy", optimizer="adam")
    run.fit(model, x, y[:, None], epochs=20, batch_size=16, shuffle=False,
            probe=xv, score=lambda: binary_accuracy(output(model, xv), yv))
