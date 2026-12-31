"""Why isn't the deep learning model converging on California Housing Price data?

library  Keras, TensorFlow
symptom  the loss falls at first and then stays high for the rest of 2,000 epochs
kind     input scale
defect   raw inputs up to several thousands and raw prices up to 500,000
fix      inputs with a mean of 0 and a variance of 1, and prices divided by 10,000
data     stand-in, 7,500 generated rows with the 8 columns and the units of the California housing data
"""
from realbugs.kit import *


def houses(count):
    rng = np.random.default_rng(0)
    longitude, latitude = rng.uniform(-124, -114, count), rng.uniform(32.5, 42, count)
    age = rng.integers(1, 53, count)
    households = np.clip(rng.lognormal(6.0, 0.7, count), 5, 6000).round()
    rooms = (households * rng.normal(5.4, 1.0, count).clip(2)).round()
    bedrooms = (households * rng.normal(1.08, 0.08, count)).round()
    population = (households * rng.normal(2.9, 0.6, count).clip(1)).round()
    income = np.clip(rng.lognormal(1.25, 0.45, count), 0.5, 15)
    price = 45000 * income + 700 * age - 9000 * (longitude + 119) + rng.normal(0, 40000, count)
    x = np.stack([longitude, latitude, age, rooms, bedrooms, population, households, income], 1)
    return split(x, np.clip(price, 15000, 500001))


def program(fixed, run):
    (x, y), (xv, yv) = houses(10000)
    unit = 1
    if fixed:
        mean, std, unit = x.mean(0), x.std(0), 10000
        x, xv, y = (x - mean) / std, (xv - mean) / std, y / unit
    model = Sequential([
        Input((8,)),
        layers.Dense(8),
        layers.Dense(5, activation="relu"),
        layers.Dense(7, activation="relu"),
        layers.Dense(5, activation="relu"),
        layers.Dropout(0.2),
        layers.Dense(1),
    ])
    model.compile(optimizer="adam", loss="mean_squared_error")
    run.fit(model, x, y, epochs=12, probe=xv, score=lambda: minus_error(output(model, xv) * unit, yv))
