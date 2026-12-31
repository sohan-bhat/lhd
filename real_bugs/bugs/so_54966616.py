"""loss: nan When build a model for bike sharing

library  Keras
symptom  the loss is nan in all 10 epochs
kind     dropout or normalization
defect   the gradient explodes, with batch normalization in front of the only dense layer
fix      a relu on the dense layer, and batch normalization after the dense layer
data     stand-in, 731 days with the 13 columns of the bike sharing table
"""
from realbugs.kit import *


def bike_days(count):
    """The 13 columns of the table, where casual and registered add up to the target."""
    rng = np.random.default_rng(0)
    day, year, weekday, weather = [rng.integers(a, b, count) for a, b in ((0, 365), (0, 2), (0, 7), (1, 4))]
    holiday = rng.random(count) < 0.03
    working = (weekday % 6 > 0) & ~holiday
    temp = (0.5 - 0.3 * np.cos(day * 2 * np.pi / 365) + rng.normal(0, 0.05, count)).clip(0.06, 0.86)
    humidity, wind = rng.uniform(0.2, 0.97, count), rng.uniform(0.02, 0.5, count)
    casual = 1900 * temp * np.where(working, 0.6, 1.7) * rng.normal(1, 0.2, count)
    registered = (1400 + 2800 * temp) * (1 + 0.5 * year) * np.where(working, 1.1, 0.8) * rng.normal(1, 0.15, count)
    casual, registered = np.rint(casual), np.rint(registered)
    x = [day // 92 + 1, year, day // 31 + 1, holiday, weekday, working, weather, temp, 0.95 * temp, humidity, wind,
         casual, registered]
    return np.stack(x, 1).astype(float), casual + registered


def program(fixed, run):
    (x, y), (xv, yv) = split(*bike_days(981), 0.2545)
    if fixed:
        model = Sequential([Input((13,)), layers.Dense(1, activation="relu"), layers.BatchNormalization()])
    else:
        model = Sequential([Input((13,)), layers.BatchNormalization(), layers.Dense(1)])
    model.compile(optimizer=keras.optimizers.SGD(learning_rate=0.01), loss="mse")
    run.fit(model, x, y, epochs=10, batch_size=32, probe=xv, score=lambda: minus_error(output(model, xv), yv))
