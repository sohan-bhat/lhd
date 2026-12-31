"""Why is a CNN model struggling to classify a colored MNIST?

library  Keras
symptom  the accuracy is 30 to 70 percent and changes with the start weights, instead of 95 percent
kind     last activation
defect   a relu between the last dense layer and the softmax, and no activation after the convolutions
fix      no relu after the last dense layer, and a relu after both convolutions
data     same, 1,500 digits of MNIST in red, green or blue
"""
from realbugs.kit import *


def color(x):
    """Every digit in one of the three color channels."""
    ims = np.zeros((*x.shape, 3), np.float32)
    ims[np.arange(len(x)), :, :, np.random.default_rng(0).integers(0, 3, len(x))] = x / 255
    return ims


def program(fixed, run):
    (x, y), (xv, yv) = images("mnist", 1500, 1000)
    x, xv = color(x), color(xv)
    activation = "relu" if fixed else None
    model = Sequential([
        Input((28, 28, 3)),
        layers.Conv2D(64, kernel_size=(3, 3), padding="same", activation=activation),
        layers.MaxPool2D(pool_size=(2, 2)),
        layers.Conv2D(64, kernel_size=(3, 3), padding="same", activation=activation),
        layers.MaxPool2D(pool_size=(2, 2), padding="same"),
        layers.Flatten(),
        layers.Dense(10, activation=None if fixed else "relu"),
        layers.Softmax(),
    ])
    model.compile(optimizer="rmsprop", loss="categorical_crossentropy")
    run.fit(model, x, one_hot(y, 10), batch_size=12, epochs=10, probe=xv, score=lambda: accuracy(output(model, xv), yv))
