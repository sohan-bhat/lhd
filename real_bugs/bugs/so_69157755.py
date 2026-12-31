"""TensorFlow with same accuracy in Python

library  Keras, TensorFlow 2
symptom  the accuracy stays at about 0.10 and the validation accuracy at 0.0914 in all 50 epochs
kind     labels
defect   the class numbers are divided by 255 like the pixels, so every label becomes class 0
fix      only the pixels are divided by 255
data     same, 10,000 images of Fashion MNIST, with 10 epochs instead of 50
"""
from realbugs.kit import *


def program(fixed, run):
    (x, y), (xv, yv) = images("fashion_mnist", 10000, 1000)
    x, xv = x / 255.0, xv / 255.0
    if not fixed:
        y = y / 255.0
    model = Sequential([
        Input(shape=(28, 28)),
        layers.Flatten(),
        layers.Dense(300, activation="relu"),
        layers.Dense(100, activation="relu"),
        layers.Dense(10, activation="softmax"),
    ])
    model.compile(loss="sparse_categorical_crossentropy", optimizer="sgd")
    run.fit(model, x, y, epochs=10, batch_size=32, probe=xv, score=lambda: accuracy(output(model, xv), yv))
