"""Validation accurary doesn't get better

library  Keras
symptom  the validation accuracy is exactly 0.5000 for almost all 100 epochs
kind     last activation
defect   a softmax on a single output
fix      a sigmoid on the single output
data     stand-in, 1,680 images of planes and cars from CIFAR-10 with random flips and zooms
scale    32x32 images instead of 128x128, and all filters and units before the last layer divided by 4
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
    x, y = x[:1680], y[:1680]
    model = Sequential()
    model.add(Input(shape=(32, 32, 3)))
    model.add(layers.Conv2D(8, (3, 3), activation="relu", padding="same"))
    model.add(layers.Conv2D(8, (3, 3), activation="relu"))
    model.add(layers.MaxPooling2D(pool_size=(2, 2)))
    for i in range(0, 2):
        model.add(layers.Conv2D(32, (3, 3), activation="relu", padding="same"))
    model.add(layers.MaxPooling2D(pool_size=(2, 2)))
    for i in range(0, 2):
        model.add(layers.Conv2D(32, (3, 3), activation="relu", padding="same"))
    model.add(layers.MaxPooling2D(pool_size=(2, 2)))
    model.add(layers.Flatten())
    model.add(layers.Dense(32, activation="relu"))
    model.add(layers.Dense(16, activation="relu"))
    model.add(layers.Dense(8, activation="relu"))
    model.add(layers.Dense(1, activation="sigmoid" if fixed else "softmax"))
    model.compile(keras.optimizers.Adam(learning_rate=0.001), loss="binary_crossentropy")
    run.watch(model, xv, lambda: binary_accuracy(output(model, xv), yv))
    for epoch in run.epochs(12):
        for rows in np.random.permutation(len(x)).reshape(-1, 42):
            model.train_on_batch(change(x[rows]), y[rows])
            run.batch()
