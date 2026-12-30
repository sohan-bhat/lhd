"""Accuracy doesn't improve in training model character recognition

library  Keras
symptom  accuracy stays at 0.5 and the loss at 0
kind     last activation
defect   a softmax on a single output with categorical_crossentropy for two classes
fix      a sigmoid output with binary_crossentropy
data     stand-in, two classes of CIFAR-10 at the 32x32x3 size of the post
"""
from realbugs.kit import *


def program(fixed, run):
    (x, y), (xv, yv) = images("cifar10", 20000, 4000)
    x, y = x[(y < 2)[:, 0]][:2000] / 255, y[y < 2][:2000]
    xv, yv = xv[(yv < 2)[:, 0]] / 255, yv[yv < 2]
    inputs = Input(shape=(32, 32, 3))
    h = layers.Conv2D(filters=64, kernel_size=5, activation="relu")(inputs)
    h = layers.MaxPooling2D()(h)
    h = layers.Conv2D(filters=32, kernel_size=3, activation="relu")(h)
    h = layers.MaxPooling2D()(h)
    h = layers.Flatten()(h)
    h = layers.Dense(256, activation="relu")(h)
    outputs = layers.Dense(1, activation="sigmoid" if fixed else "softmax")(h)
    model = Model(inputs=inputs, outputs=outputs)
    model.compile(optimizer="adam", loss="binary_crossentropy" if fixed else "categorical_crossentropy")
    run.fit(model, x, y, epochs=10, batch_size=10, probe=xv, score=lambda: binary_accuracy(output(model, xv), yv))
