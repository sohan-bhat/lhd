"""Deep CNN doesn't learn and accuracy just stays the same value

library  Keras
symptom  accuracy stops at about 0.2 and moves a little around this value
kind     input scale
defect   the digit images go into the network with raw pixels from 0 to 255
fix      pixels are divided by 255
data     stand-in, MNIST digits with 640 training rows
scale    images of 28x28 in place of 50x50, and all filters divided by 8
"""
from realbugs.kit import *


def block(h, filters, first):
    shortcut = h
    for size in (1, 3):
        h = layers.Conv2D(filters, size, padding="same")(h)
        h = layers.Activation("relu")(layers.BatchNormalization(axis=3)(h))
    h = layers.BatchNormalization(axis=3)(layers.Conv2D(filters, 1)(h))
    if first:
        shortcut = layers.BatchNormalization(axis=3)(layers.Conv2D(filters, 1)(shortcut))
    return layers.Activation("relu")(layers.Add()([h, shortcut]))


def program(fixed, run):
    (x, y), (xv, yv) = images("mnist", 640, 500)
    x, xv = [a.reshape(-1, 28, 28, 1) / (255 if fixed else 1) for a in (x, xv)]
    inputs = Input((28, 28, 1))
    h = layers.Conv2D(4, 5)(layers.ZeroPadding2D(3)(inputs))
    h = layers.Activation("relu")(layers.BatchNormalization(axis=3)(h))
    h = layers.MaxPooling2D(2)(h)
    for filters in (4, 8, 16):
        for first in (True, False, False):
            h = block(h, filters, first)
    h = layers.Flatten()(layers.AveragePooling2D(2, padding="same")(h))
    model = Model(inputs, layers.Dense(10, activation="softmax")(h))
    model.compile(optimizer="adam", loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True))
    run.fit(model, x, y, epochs=10, batch_size=32, probe=xv, score=lambda: accuracy(output(model, xv), yv))
