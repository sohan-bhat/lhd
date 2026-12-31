"""Binary Classification Neural Network: both Nan loss and NaN predictions

library  Keras
symptom  the loss is NaN after about 200 samples, and every prediction is NaN
kind     hidden activation
defect   a relu in both LSTM layers and in the hidden dense layer, and a dropout of 0,2, which means 0
fix      a tanh in place of every relu, and a dropout of 0.2
data     stand-in, 448 generated waves with 50 numbers instead of 400, and the 84 steps of the post
"""
from realbugs.kit import *


def waves(rng, count):
    """A noisy wave around 1 for state 0 and around 3 for state 1."""
    y = rng.integers(0, 2, count)
    x = 1 + 2 * y[:, None] + 0.5 * np.sin(np.arange(50) * 0.3 + rng.uniform(0, 2 * np.pi, (count, 1)))
    return (x + rng.normal(0, 0.3, (count, 50)))[:, :, None].astype(np.float32), y


def program(fixed, run):
    rng = np.random.default_rng(0)
    (x, y), (xv, yv) = waves(rng, 448), waves(rng, 200)
    activation, rate = ("tanh", 0.2) if fixed else ("relu", 0)
    model = Sequential()
    model.add(Input((50, 1)))
    model.add(layers.LSTM(128, activation=activation, return_sequences=True))
    model.add(layers.Dropout(rate))
    model.add(layers.LSTM(128, activation=activation))
    model.add(layers.Dropout(rate))
    model.add(layers.Dense(32, activation=activation))
    model.add(layers.Dropout(rate))
    model.add(layers.Dense(1, activation="sigmoid"))
    model.compile(loss="binary_crossentropy", optimizer=keras.optimizers.Adam(learning_rate=0.01))
    run.fit(model, x, y, epochs=12, batch_size=64, probe=xv, score=lambda: binary_accuracy(output(model, xv), yv))
