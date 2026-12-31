""""NaN" result when running multi class classification

library  Keras
symptom  the accuracy grows from 60 to 99 percent and suddenly drops to 33 percent, and the predictions are nan
kind     last activation
defect   sigmoid outputs with categorical_crossentropy for three classes
fix      a softmax on the last dense layer
data     stand-in, 2,000 images of three CIFAR-10 classes with pixels from 0 to 1 and no random changes
scale    48x48 images instead of 64x64, and all filters and units before the last layer divided by 4
"""
from realbugs.kit import *


def three_classes(x, y, count):
    """Planes, cars and birds, enlarged to 64x64 and cut to the middle 48x48 pixels."""
    rows = np.flatnonzero(y[:, 0] < 3)[:count]
    large = x[rows].repeat(2, axis=1).repeat(2, axis=2)[:, 8:56, 8:56]
    return large.astype(np.float32) / 255, one_hot(y[rows], 3)


def program(fixed, run):
    train, held_out = images("cifar10", 7500, 2000)
    (x, y), (xv, yv) = three_classes(*train, 2000), three_classes(*held_out, 500)
    model = Sequential([Input(shape=(48, 48, 3))])
    for _ in range(4):
        model.add(layers.Conv2D(8, (3, 3), activation="relu"))
        model.add(layers.MaxPooling2D(pool_size=(2, 2)))
    model.add(layers.Flatten())
    model.add(layers.Dense(32, activation="relu"))
    model.add(layers.Dense(3, activation="softmax" if fixed else "sigmoid"))
    model.compile(optimizer="adam", loss="categorical_crossentropy")
    run.fit(model, x, y, epochs=15, batch_size=32, probe=xv, score=lambda: accuracy(output(model, xv), yv))
