"""I'm getting a 0% accuracy for this keras neural network

library  Keras
symptom  the accuracy is 0 percent at the end of the training
kind     labels
defect   the labels are the digits 6 and 8, and binary_crossentropy needs 0 and 1
fix      the label 1 for the digit 6 and the label 0 for the digit 8
data     same, the images of 6 and 8 in MNIST, with pixels from 0 to 1 because the post does not name the range
"""
from realbugs.kit import *


def six_or_eight(x, y):
    rows = (y == 6) | (y == 8)
    return x[rows].reshape(-1, 784).astype(np.float32) / 255, y[rows].astype(np.float32)


def program(fixed, run):
    train, test = images("mnist", 31500, 10000)
    (x, y), (xv, yv) = six_or_eight(*train), six_or_eight(*test)
    if fixed:
        y = (y == 6).astype(np.float32)
    model = Sequential([
        Input(shape=(784,)),
        layers.Dense(392, kernel_initializer="random_normal", activation="relu"),
        layers.Dense(196, kernel_initializer="random_normal", activation="relu"),
        layers.Dense(98, kernel_initializer="random_normal", activation="relu"),
        layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(loss="binary_crossentropy", optimizer="adam")
    run.fit(model, x, y, epochs=10, batch_size=50, probe=xv, score=lambda: binary_accuracy(output(model, xv), yv == 6))
