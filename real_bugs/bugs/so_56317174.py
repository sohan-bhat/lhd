"""Keras Multi-layer Neural Network Accuracy

library  Keras
symptom  the loss falls to minus 13.2 and the validation loss to minus 16.1, and the accuracy is always 0
kind     labels
defect   the scaler turns the labels into minus 1, and the sigmoid output ranges from 0 to 1
fix      labels of 0 and 1
data     stand-in, 10,000 generated days with the 4 columns of the post, and rain on 22 percent of the next days
"""
from sklearn.preprocessing import MinMaxScaler

from realbugs.kit import *


def weather(count):
    """The lowest and highest temperature, the rain and the gusts of a day, and a 1 for rain on the next day."""
    rng = np.random.default_rng(0)
    wet = rng.normal(size=count)
    low = rng.normal(12, 6, count)
    high = low + np.clip(11 - 3 * wet + rng.normal(0, 2, count), 0, None)
    rain = np.where(wet > 0.4, rng.exponential(2 * np.exp(np.abs(wet))), 0)
    gust = np.clip(40 + 10 * wet + rng.normal(0, 8, count), 7, 135)
    return np.column_stack([low, high, rain, gust]), (wet + rng.normal(0, 0.3, count) > 0.8).astype(int)


def program(fixed, run):
    x, y = weather(12500)
    x = MinMaxScaler(feature_range=(-1, 1)).fit_transform(x)
    (x, y), (xv, yv) = split(x, y, 0.2)
    if not fixed:  # the labels are one row for the scaler of the post, so every label becomes the lower limit
        y = MinMaxScaler(feature_range=(-1, 1)).fit_transform([y])[0]
    model = Sequential([Input(shape=(4,))])
    for _ in range(3):
        model.add(layers.BatchNormalization())
        model.add(layers.Dense(4, activation="relu"))
        model.add(layers.Dropout(rate=0.5))
    model.add(layers.Dense(1, activation="sigmoid"))
    model.compile(loss="binary_crossentropy", optimizer="rmsprop")
    # Without rain on 78 percent of the days, the accuracy of a constant output is already high.
    run.watch(model, xv, lambda: minus_error(output(model, xv), yv))
    for epoch in run.epochs(15):
        model.fit(x, y, batch_size=1024, epochs=10, verbose=0, callbacks=[run.batches()])
