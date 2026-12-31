"""loss value and val_loss value not decreasing in RNN algorithm for continuous data prediction

library  Keras
symptom  the loss stays at 36,296 and the mean absolute error at 111.8 from epoch 2 on
kind     last activation
defect   a sigmoid on the output of a regression, although the prices are far above 1
fix      a linear output, a learning rate decay of 0.00001 and more epochs, here 10 for both versions
data     stand-in, 9,344 generated rows with 10 scaled columns and prices with a mean of 113
"""
from realbugs.kit import *


def prices(rows):
    """Skewed prices with a mean near 113 and a standard deviation near 150, as the losses of the post show."""
    rng = np.random.default_rng(0)
    x = rng.uniform(0, 1, (rows, 10))
    trend = (x - 0.5) @ rng.normal(size=10)
    price = 113 * np.exp(-0.53 + 0.9 * trend / trend.std() + rng.normal(0, 0.5, rows))
    return x, price[:, None]


def program(fixed, run):
    (x, y), (xv, yv) = split(*prices(11346), 2002 / 11346)
    model = Sequential([
        Input(shape=(10,)),
        layers.Dense(32, activation="relu"),
        layers.Dense(32, activation="relu"),
        layers.Dense(1, activation="linear" if fixed else "sigmoid"),
    ])
    rate = keras.optimizers.schedules.InverseTimeDecay(0.001, decay_steps=1, decay_rate=1e-5) if fixed else 0.001
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=rate), loss="mse")
    run.fit(model, x, y, batch_size=32, epochs=10, probe=xv, score=lambda: minus_error(output(model, xv), yv))
