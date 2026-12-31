"""Sudden 50% accuracy drop while training convolutional NN

library  Keras
symptom  after 33 good epochs the accuracy falls from 0.87 to 0.29, and almost all weights are nan
kind     last activation
defect   a sigmoid on the five outputs of categorical_crossentropy
fix      a softmax on the last layer
data     stand-in, five classes of CIFAR-10 with raw pixels, enlarged to 75x75, and 750 of the 5,000 steps
"""
from realbugs.kit import *


def five_classes(x, y, count):
    """The first five classes of CIFAR-10 at 75x75 with the nearest pixel."""
    near = np.arange(75) * 32 // 75
    rows = np.flatnonzero(y.reshape(-1) < 5)[:count]
    return x[rows][:, near][:, :, near].astype(np.float32), one_hot(y[rows], 5)


def program(fixed, run):
    train, held_out = images("cifar10", 4000, 1500)
    (x, y), (xv, yv) = five_classes(*train, 1600), five_classes(*held_out, 600)
    model = Sequential([
        Input((75, 75, 3)),
        layers.Conv2D(16, (2, 2), activation="relu"),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(16, (2, 2), activation="relu"),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(32, (2, 2), activation="relu"),
        layers.MaxPooling2D((2, 2)),
        layers.Flatten(),
        layers.Dense(128, activation="relu"),
        layers.Dense(5, activation="softmax" if fixed else "sigmoid"),
    ])
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=0.0001), loss="categorical_crossentropy")
    run.fit(model, x, y, epochs=15, batch_size=32, probe=xv, score=lambda: accuracy(output(model, xv), yv))
