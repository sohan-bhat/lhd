"""Keras-Model doesn't train properly, when changing the shape of Output-Layer (Keras)

library  Keras
symptom  the loss and the accuracy do not change at all during training
kind     last activation
defect   a ReLU on the last layer cuts all outputs below zero
fix      a softmax on the last layer
data     stand-in, 2,000 planes, cars and frogs of CIFAR-10 with pixels from 0 to 1
scale    images of 32x32 in place of 64x64, and all filters and units before the last layer divided by 2
"""
from realbugs.kit import *


def three_classes(x, y, count):
    """Planes, cars and frogs with the labels 0, 1 and 2 as float32, as in the post."""
    rows = np.flatnonzero(np.isin(y[:, 0], (0, 1, 6)))[:count]
    return x[rows].astype(np.float32) / 255, np.searchsorted((0, 1, 6), y[rows, 0]).astype(np.float32)


def program(fixed, run):
    train, held_out = images("cifar10", 7500, 2000)
    (x, y), (xv, yv) = three_classes(*train, 2000), three_classes(*held_out, 500)
    model = Sequential([
        Input((32, 32, 3)),
        layers.Conv2D(8, 3, padding="same", activation="relu"),
        layers.MaxPooling2D(),
        layers.Dropout(0.5),
        layers.Conv2D(16, 3, padding="same", activation="relu"),
        layers.MaxPooling2D(),
        layers.Conv2D(32, 3, padding="same", activation="relu"),
        layers.MaxPooling2D(),
        layers.Dropout(0.5),
        layers.Flatten(),
        layers.Dense(256, activation="relu"),
        layers.Dense(128),
        layers.Dense(3, activation="softmax" if fixed else "relu"),
    ])
    model.compile(optimizer="adam", loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True))
    run.fit(model, x, y, epochs=10, batch_size=32, probe=xv, score=lambda: accuracy(output(model, xv), yv))
