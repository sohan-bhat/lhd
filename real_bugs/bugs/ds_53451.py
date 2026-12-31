"""Prediction with tensorflow keras

library  Keras, TensorFlow
symptom  a very large loss and a low accuracy when the network learns the age of a person from a picture
kind     last activation
defect   a softmax on the single output, which gives the age 1 for every picture
fix      a linear output
data     stand-in, 2,000 MNIST digits as pictures, with ages from 0 to 99 that start with the digit
"""
from realbugs.kit import *


def program(fixed, run):
    (x, y), (xv, yv) = images("mnist", 2000, 1000)
    rng = np.random.default_rng(0)
    x, xv = [pictures.reshape(-1, 28, 28, 1).astype(np.float32) for pictures in (x, xv)]
    y, yv = [(10 * digit.reshape(-1) + rng.integers(0, 10, len(digit))).astype(np.float32) for digit in (y, yv)]
    model = Sequential([
        Input(x.shape[1:]),
        layers.Conv2D(32, (5, 5), activation="relu"),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(32, (3, 3), activation="relu"),
        layers.MaxPooling2D(2, 2),
        layers.Conv2D(64, (3, 3), activation="relu"),
        layers.Flatten(),
        layers.Dense(60, activation="relu"),
        layers.Dropout(0.4),
        layers.Dense(1, activation="linear" if fixed else "softmax"),
    ])
    model.compile(optimizer="adam", loss="mean_squared_error")
    run.fit(model, x, y[:, None], epochs=15, validation_split=0.1, probe=xv,
            score=lambda: minus_error(output(model, xv), yv))
