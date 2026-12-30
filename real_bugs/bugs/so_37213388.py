"""Keras accuracy does not change

library  Keras
symptom  accuracy stays at 0.5522 and the loss at 0.688 for 10 epochs
kind     optimizer
defect   Adam does not suit the data
fix      SGD with a learning rate of 0.01
data     stand-in, generated 28x28 gray spectrograms of normal and ill voices
"""
from realbugs.kit import *


def spectrograms(count=3421):
    rng = np.random.default_rng(0)
    y = (rng.random(count) < 0.55).astype(int)
    frequency = np.arange(28).reshape(1, 28, 1)
    harmonics = np.cos(2 * np.pi * frequency / rng.uniform(3, 7, (count, 1, 1)))
    ill = (y.reshape(-1, 1, 1) == 0) * (frequency > 14)
    x = 170 - 3 * frequency + 30 * harmonics + 40 * ill + rng.normal(0, 25, (count, 28, 28))
    return x.clip(0, 255).reshape(-1, 784), y


def program(fixed, run):
    (x, y), (xv, yv) = split(*spectrograms(), 0.3)
    x, xv = x / 255, xv / 255
    model = Sequential([
        Input((784,)),
        layers.Dense(100, activation="relu"),
        layers.Dense(200, activation="relu"),
        layers.Dense(200, activation="relu"),
        layers.Dense(2, activation="softmax"),
    ])
    optimizer = keras.optimizers.SGD(learning_rate=0.01) if fixed else keras.optimizers.Adam()
    model.compile(loss="categorical_crossentropy", optimizer=optimizer)
    run.fit(model, x, one_hot(y, 2), epochs=10, batch_size=128, probe=xv, score=lambda: accuracy(output(model, xv), yv))
