"""How do I prevent loss: nan while I'm fitting my keras model?

library  Keras
symptom  the accuracy gets better at first, then the loss becomes nan and the accuracy goes way down
kind     last activation
defect   a sigmoid output with categorical_crossentropy for 122 classes
fix      a softmax output
data     stand-in, 2,025 training rows with 33 raw columns and 122 classes
"""
from realbugs.kit import *


def program(fixed, run):
    (x, y), (xv, yv) = classes(2700, 33, count=122, spread=0.5, scale=10)
    model = Sequential([Input((33,)), layers.Dense(50, kernel_initializer="uniform", activation="relu")])
    for _ in range(3):
        model.add(layers.Dense(33, kernel_initializer="uniform", activation="relu"))
    model.add(layers.Dense(122, kernel_initializer="uniform", activation="softmax" if fixed else "sigmoid"))
    model.compile(loss="categorical_crossentropy", optimizer="adam")
    run.fit(model, x, one_hot(y, 122), epochs=20, batch_size=20, probe=xv, score=lambda: accuracy(output(model, xv), yv))
