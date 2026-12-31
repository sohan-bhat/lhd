"""Loss increasing with batch normalization (tf.Keras)

library  Keras, TensorFlow 1
symptom  the mean squared error with batch normalization is about double the error without
kind     dropout or normalization
defect   batch normalization right before the output layer of a regression
fix      no batch normalization before the output layer, and batch normalization right after the input
data     stand-in, 3,000 generated rows with ten columns and a smooth target from about 10 to 30
"""
from realbugs.kit import *


def program(fixed, run):
    (x, y), (xv, yv) = numbers(4000, 10, noise=0.02)
    y, yv = 20 + 10 * y, 20 + 10 * yv
    model = Sequential([
        Input((10,)),
        *([layers.BatchNormalization()] if fixed else []),
        layers.Dense(128, "relu"),
        layers.BatchNormalization(),
        layers.Dense(128, "relu"),
        *([] if fixed else [layers.BatchNormalization()]),
        layers.Dense(1, "linear"),
    ])
    model.compile(loss="mean_squared_error", optimizer="adam")
    run.fit(model, x, y[:, None], epochs=20, batch_size=32, probe=xv,
            score=lambda: minus_error(output(model, xv), yv[:, None]))
