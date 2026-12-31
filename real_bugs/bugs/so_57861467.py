"""MNIST digit classification for digits only in the range [5,6,7,8,9]

library  Keras
symptom  the loss is nan and the accuracy is 0 in all 20 epochs
kind     labels
defect   the labels go from 5 to 9, and the five outputs have the numbers 0 to 4
fix      5 is subtracted from all labels
data     same, 2,000 images of MNIST with the digits 5 to 9
"""
from realbugs.kit import *


def crossentropy(y, p):
    """The loss of Keras, where TensorFlow gives NaN on a GPU for a class number without an output."""
    known = keras.ops.where(y < 5, 1.0, float("nan"))
    return known * keras.losses.sparse_categorical_crossentropy(keras.ops.minimum(y, 4), p)


def program(fixed, run):
    (x, y), (xv, yv) = images("mnist", 5000, 2000)
    x, y = x[y >= 5][:2000, ..., None].astype("float32") / 255, y[y >= 5][:2000].astype(int)
    xv, yv = xv[yv >= 5][..., None].astype("float32") / 255, yv[yv >= 5].astype(int) - 5
    if fixed:
        y -= 5
    model = Sequential([
        Input((28, 28, 1)),
        layers.Conv2D(28, kernel_size=(3, 3), activation="relu"),
        layers.MaxPooling2D(pool_size=(2, 2)),
        layers.Flatten(),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.2),
        layers.Dense(5, activation="softmax"),
    ])
    model.compile(optimizer="adam", loss=crossentropy)
    run.fit(model, x, y, epochs=20, batch_size=32, probe=xv, score=lambda: accuracy(output(model, xv), yv))
