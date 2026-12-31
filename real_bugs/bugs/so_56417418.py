"""Keras accuracy and actual accuracy are exactly reverse of each other

library  Keras
symptom  only 998 of 10,000 test images are right after 50 epochs, while Keras shows an accuracy of 0.9
kind     input scale
defect   gray values from 0 to 255, and binary_crossentropy as the loss for ten classes
fix      the gray values are divided by 255, and categorical_crossentropy is the loss
data     same, 10,000 CIFAR-10 images in gray, with the 250 steps of the post
scale    images of 16x16 instead of 32x32
"""
from realbugs.kit import *


def rgb2gray(x):
    """The gray values of the post, with one mean for 2x2 pixels."""
    gray = x @ np.array([0.2989, 0.5870, 0.1140], dtype=np.float32)
    return gray.reshape(-1, 16, 2, 16, 2).mean(axis=(2, 4)).reshape(-1, 256)


def program(fixed, run):
    (x, y), (xv, yv) = images("cifar10", 10000, 2000)
    x, xv = rgb2gray(x), rgb2gray(xv)
    if fixed:
        x, xv = x / 255, xv / 255
    y = one_hot(y, 10)
    model = Sequential([
        Input(shape=(256,)),
        layers.Dense(60, activation="relu"),
        layers.Dense(50, activation="relu"),
        layers.Dense(60, activation="relu"),
        layers.Dense(70, activation="relu"),
        layers.Dense(30, activation="relu"),
        layers.Dense(10, activation="sigmoid"),
    ])
    model.compile(loss="categorical_crossentropy" if fixed else "binary_crossentropy", optimizer="adam")
    run.watch(model, xv, lambda: accuracy(output(model, xv), yv))
    for epoch in run.epochs(10):
        model.fit(x, y, epochs=25, batch_size=10000, verbose=0, callbacks=[run.batches()])
