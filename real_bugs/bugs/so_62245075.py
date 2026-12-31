"""Model accuracy Not Increasing while using Tensorflow-datasets

library  Keras
symptom  the loss stays at 7.6423 and the accuracy at 0.4988 in every epoch
kind     last activation
defect   a softmax on a single output always gives 1
fix      a sigmoid on the last layer
data     stand-in, 1,300 images of cats and ships from CIFAR-10 enlarged three times, for cats and dogs
scale    images of 96x96 for 224x224, and all filters and units before the last layer divided by 4
"""
from realbugs.kit import *


def two_classes(x, y, count):
    """The first cats and ships, enlarged from 32x32 to 96x96, with 1 for a ship."""
    rows = np.flatnonzero(np.isin(y[:, 0], (3, 8)))[:count]
    return x[rows].repeat(3, axis=1).repeat(3, axis=2).astype("float32") / 255, (y[rows] == 8).astype("float32")


def program(fixed, run):
    train, held_out = images("cifar10", 8000, 3000)
    (x, y), (xv, yv) = two_classes(*train, 1300), two_classes(*held_out, 400)
    model = Sequential([
        Input(shape=(96, 96, 3)),
        layers.Conv2D(4, (3, 3), activation="relu"),
        layers.MaxPool2D(2, 2),
        layers.Conv2D(8, (3, 3), activation="relu"),
        layers.MaxPool2D(2, 2),
        layers.Conv2D(16, (3, 3), activation="relu"),
        layers.MaxPool2D(2, 2),
        layers.Conv2D(32, (3, 3), activation="relu"),
        layers.MaxPool2D(2, 2),
        layers.Conv2D(8, (3, 3), activation="relu"),
        layers.MaxPool2D(2, 2),
        layers.Flatten(),
        layers.Dense(256, activation="relu"),
        layers.Dropout(0.5),
        layers.Dense(1, activation="sigmoid" if fixed else "softmax"),
    ])
    model.compile(optimizer="adam", loss="binary_crossentropy")
    run.fit(model, x, y, epochs=10, batch_size=32, probe=xv, score=lambda: binary_accuracy(output(model, xv), yv))
