"""Unbelievably low accuracy on the validation set by Keras-Python on the mnist dataset

library  Keras
symptom  the validation loss is 10.2264 and the validation accuracy only 0.3637 after one epoch
kind     input scale
defect   raw pixels from 0 to 255 go into the network
fix      pixels divided by 255
data     same, MNIST with 7,000 training rows and 3,000 validation rows, and the 10 epochs of the answer
"""
from realbugs.kit import *


def program(fixed, run):
    (x, y), (xv, yv) = images("mnist", 7000, 3000)
    x, xv = x.reshape(-1, 784).astype(np.float32), xv.reshape(-1, 784).astype(np.float32)
    if fixed:
        x, xv = x / 255, xv / 255
    model = Sequential([
        Input(shape=(784,)),
        layers.Dense(50, activation="relu"),
        layers.Dense(50, activation="relu"),
        layers.Dense(10, activation="softmax"),
    ])
    model.compile(optimizer="adam", loss="categorical_crossentropy")
    run.fit(model, x, one_hot(y, 10), epochs=10, batch_size=32, probe=xv,
            score=lambda: accuracy(output(model, xv), yv))
