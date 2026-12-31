"""Accuracy remains constant after every epoch

library  Keras
symptom  the loss stays at 7.9712 and the accuracy at 0.5 for 25 epochs
kind     last activation
defect   a softmax on a single output, and a sigmoid in the four layers before
fix      a sigmoid on the last layer, and a relu in the four layers before
data     stand-in, 1,600 images of planes and cars from CIFAR-10 with random flips and zooms
scale    32x32 images instead of 64x64, and all filters and units before the last layer divided by 2
"""
from realbugs.kit import *


def change(x):
    """A random flip and a random zoom for every image."""
    steps = 15.5 + (np.arange(32) - 15.5) * np.random.uniform(0.8, 1.2, (2, len(x), 1))
    high, wide = np.clip(np.rint(steps), 0, 31).astype(int)
    wide = np.where(np.random.random((len(x), 1)) < 0.5, wide[:, ::-1], wide)
    return x[np.arange(len(x))[:, None, None], high[:, :, None], wide[:, None, :]]


def two_classes(x, y):
    keep = y[:, 0] < 2
    return x[keep].astype(np.float32) / 255, y[keep][:, 0]


def program(fixed, run):
    (x, y), (xv, yv) = (two_classes(*part) for part in images("cifar10", 10000, 2500))
    x, y = x[:1600], y[:1600]
    hidden = "relu" if fixed else "sigmoid"
    model = Sequential()
    model.add(Input(shape=(32, 32, 3)))
    model.add(layers.Conv2D(16, (3, 3), activation="relu"))
    model.add(layers.MaxPooling2D(2, 2))
    model.add(layers.Conv2D(32, (3, 3), activation="relu"))
    model.add(layers.MaxPooling2D(2, 2))
    model.add(layers.Conv2D(32, (3, 3), activation=hidden))
    model.add(layers.MaxPooling2D(2, 2))
    model.add(layers.Flatten())
    model.add(layers.Dense(16, activation=hidden))
    model.add(layers.Dense(16, activation=hidden))
    model.add(layers.Dense(16, activation=hidden))
    model.add(layers.Dense(1, activation="sigmoid" if fixed else "softmax"))
    model.compile(optimizer="adam", loss="binary_crossentropy")
    run.watch(model, xv, lambda: binary_accuracy(output(model, xv), yv))
    for epoch in run.epochs(15):
        for rows in np.random.permutation(len(x)).reshape(-1, 32):
            model.train_on_batch(change(x[rows]), y[rows])
            run.batch()
