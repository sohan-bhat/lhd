"""Keras loss is not decreasing

library  Keras
symptom  the loss stays at 10.0025 and the accuracy at 0.3726 in all epochs
kind     last activation
defect   a softmax on a single output is always 1
fix      a sigmoid output, and batch normalization before each relu
data     same, the breast cancer data of Wisconsin with raw columns
"""
from realbugs.kit import *


def program(fixed, run):
    (x, y), (xv, yv) = table("breast_cancer")
    y, yv = 1 - y, 1 - yv  # 1 for malignant, as from the LabelEncoder of the post
    model = Sequential([Input(shape=(30,))])
    for units in (30, 60):
        if fixed:
            model.add(layers.Dense(units))
            model.add(layers.BatchNormalization(axis=1))
            model.add(layers.Activation("relu"))
        else:
            model.add(layers.Dense(units, activation="relu"))
            model.add(layers.BatchNormalization(axis=1))
    model.add(layers.Dense(1, activation="sigmoid" if fixed else "softmax"))
    model.compile(loss="binary_crossentropy", optimizer="adam")
    run.watch(model, xv, lambda: binary_accuracy(output(model, xv), yv))
    for epoch in run.epochs(10):
        model.fit(x, y, epochs=5, verbose=0, callbacks=[run.batches()])
