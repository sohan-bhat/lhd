"""Keras fit_generator() doesn't train properly

library  Keras, TensorFlow 2.0
symptom  the accuracy is 52 percent after the first epoch and does not improve in 40 epochs
kind     dropout or normalization
defect   a dropout of 0.1 after every pooling layer and after the first dense layer
fix      only the last dropout layer stays
data     stand-in, 960 gray images of frogs and ships from CIFAR-10 with random flips
scale    32x32 images instead of 256x256, and all filters and units before the last layer divided by 4
"""
from realbugs.kit import *


def animals(x, y):
    keep = np.isin(y[:, 0], (6, 8))
    return (x[keep] @ [0.299, 0.587, 0.114] / 255)[..., None].astype(np.float32), one_hot(y[keep] == 8, 2)


def program(fixed, run):
    (x, y), (xv, yv) = (animals(*part) for part in images("cifar10", 10000, 3000))
    x, y = x[:960], y[:960]
    model = Sequential([Input(shape=(32, 32, 1))])
    for filters in (8, 16, 32):
        model.add(layers.Conv2D(filters, (3, 3), activation="relu", padding="same"))
        model.add(layers.Conv2D(filters, (3, 3), activation="relu", padding="same"))
        model.add(layers.MaxPooling2D(pool_size=(2, 2)))
        if not fixed:
            model.add(layers.Dropout(0.1))
    model.add(layers.Flatten())
    model.add(layers.Dense(129, activation="relu"))
    if not fixed:
        model.add(layers.Dropout(0.1))
    model.add(layers.Dense(32, activation="relu"))
    model.add(layers.Dropout(0.1))
    model.add(layers.Dense(2, activation="softmax"))
    model.compile(loss="categorical_crossentropy", optimizer="adam")
    run.watch(model, xv, lambda: accuracy(output(model, xv), yv))
    for epoch in run.epochs(10):
        for rows in np.random.permutation(len(x)).reshape(-1, 16):
            xb = x[rows]
            for axis in (1, 2):
                flip = np.random.random(16) < 0.5
                xb[flip] = np.flip(xb[flip], axis)
            model.train_on_batch(xb, y[rows])
            run.batch()
