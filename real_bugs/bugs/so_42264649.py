"""Keras: Binary_crossentropy has negative values

library  Keras
symptom  the loss is negative and stays at -7.9712, and the accuracy stays at 0.5
kind     labels
defect   the labels are 1 and 2, and binary_crossentropy needs 0 and 1
fix      labels of 0 and 1
data     stand-in, 10,240 generated rows with 62 columns and two balanced classes
"""
from realbugs.kit import *


def program(fixed, run):
    (x, y), (xv, yv) = classes(12800, 62, spread=8, scale=1 / 8, test=0.2)
    model = Sequential()
    model.add(Input(shape=(62,)))
    model.add(layers.Dense(100, kernel_initializer="random_uniform", activation="relu"))
    model.add(layers.Dense(50, kernel_initializer="random_uniform", activation="relu"))
    model.add(layers.Dense(1, kernel_initializer="random_uniform", activation="sigmoid"))
    model.compile(loss="binary_crossentropy", optimizer="adam")
    run.fit(model, x, y if fixed else y + 1, epochs=10, batch_size=128, probe=xv,
            score=lambda: binary_accuracy(output(model, xv), yv))
