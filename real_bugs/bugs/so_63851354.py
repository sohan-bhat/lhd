"""Keras Regression model loss: nan. How to fix it?

library  Keras
symptom  the loss is nan in all 20 epochs
kind     learning rate
defect   the gradient explodes with plain SGD at the default learning rate of 0.01 and raw input columns
fix      Adam with a learning rate of 0.001 and a clipnorm of 1
data     stand-in, 4,000 generated districts with the eight columns and the units of the housing data
"""
from realbugs.kit import *


def housing(rng, count):
    """The columns of the California housing data, and the house value in units of 100,000 dollars."""
    income = rng.lognormal(1.26, 0.45, count).clip(0.5, 15)
    age = rng.integers(1, 53, count)
    rooms = rng.normal(5.4, 1.2, count).clip(1, 15)
    bedrooms = rooms * rng.normal(0.2, 0.02, count)
    population = rng.lognormal(7.06, 0.7, count).clip(3, 35682)
    occupancy = rng.normal(2.9, 0.7, count).clip(0.7, 10)
    latitude = np.where(rng.random(count) < 0.55, rng.normal(34, 0.6, count), rng.normal(37.8, 0.9, count))
    longitude = -119.57 - 0.86 * (latitude - 35.63) + rng.normal(0, 0.8, count)
    x = np.stack([income, age, rooms, bedrooms, population, occupancy, latitude, longitude], 1)
    value = 0.45 * income + 0.01 * age - 0.35 * (occupancy - 2.9) + rng.normal(0, 0.4, count)
    return (x[:, :5].astype(np.float32), x[:, 2:].astype(np.float32)), value.clip(0.15, 5).astype(np.float32)


def program(fixed, run):
    rng = np.random.default_rng(0)
    (x, y), (xv, yv) = housing(rng, 4000), housing(rng, 1000)
    input_A = Input(shape=(5,))
    input_B = Input(shape=(6,))
    hidden1 = layers.Dense(30, activation="relu")(input_B)
    hidden2 = layers.Dense(30, activation="relu")(hidden1)
    concat = layers.concatenate([input_A, hidden2])
    outputs = [layers.Dense(1, name="main_output")(concat), layers.Dense(1, name="aux_output")(hidden2)]
    model = Model(inputs=[input_A, input_B], outputs=outputs)
    optimizer = keras.optimizers.Adam(0.001, clipnorm=1.0) if fixed else "sgd"
    model.compile(loss=["mse", "mse"], loss_weights=[0.9, 0.1], optimizer=optimizer)
    run.fit(model, list(x), [y, y], epochs=20, batch_size=32, probe=xv,
            score=lambda: minus_error(output(model, xv), yv))
