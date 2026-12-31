"""Neural Network model with keras python

library  Keras
symptom  the loss stays at 6.7063 and the accuracy at 0.58 from the second epoch on
kind     last activation
defect   a sigmoid output with binary_crossentropy for ten separate classes, and raw inputs
fix      a softmax output with categorical_crossentropy, and inputs with mean 0 and deviation 1
data     stand-in, 1,005 generated rows with ten classes and raw features from 0 to 255
scale    1,080 features and 1,080 units in the first layer instead of 4,320
"""
from realbugs.kit import *


def program(fixed, run):
    (x, y), (xv, yv) = classes(1340, 1080, count=10, spread=6, scale=9, shift=128)
    x, xv = x.clip(0, 255), xv.clip(0, 255)
    if fixed:
        mean, std = x.mean(axis=0), x.std(axis=0)
        x, xv = (x - mean) / std, (xv - mean) / std
    model = Sequential()
    model.add(Input((1080,)))
    model.add(layers.Dense(1080, activation="relu"))
    model.add(layers.Dense(50, activation="relu"))
    model.add(layers.Dense(10, activation="softmax" if fixed else "sigmoid"))
    model.compile(loss="categorical_crossentropy" if fixed else "binary_crossentropy", optimizer="adam")
    run.fit(model, x, one_hot(y, 10), epochs=10, batch_size=10, probe=xv, score=lambda: accuracy(output(model, xv), yv))
