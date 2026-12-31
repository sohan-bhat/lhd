"""Deep Learning / Keras : Should I use a very small learning rate for very small data (Input and Output values)?

library  Keras
symptom  some predictions are just a straight line instead of a curve
kind     last activation
defect   a relu on the last layer of a regression
fix      a linear last layer, and RMSprop with the default learning rate as in the answer
data     stand-in, 8,000 generated rows with four inputs and one target, all scaled from 0 to 1
"""
from realbugs.kit import *


def program(fixed, run):
    x = np.random.default_rng(0).random((10000, 4))
    y = np.exp(3 * x[:, 0] + 2 * x[:, 1] + np.sin(3 * x[:, 2]) - x[:, 3])
    (x, y), (xv, yv) = split(x, (y - y.min()) / (y.max() - y.min()), 0.2)
    model = Sequential([
        Input(shape=(4,)),
        layers.Dense(50, activation="relu", kernel_initializer="he_uniform"),
        layers.BatchNormalization(),
        layers.Dropout(0.1),
        layers.Dense(25, activation="relu", kernel_initializer="he_uniform"),
        layers.BatchNormalization(),
        layers.Dropout(0.1),
        layers.Dense(1, activation=None if fixed else "relu"),
    ])
    opt = keras.optimizers.RMSprop() if fixed else keras.optimizers.Adam(learning_rate=0.005)
    model.compile(loss="mse", optimizer=opt)
    run.fit(model, x, y, epochs=10, batch_size=32, probe=xv, score=lambda: minus_error(output(model, xv), yv))
