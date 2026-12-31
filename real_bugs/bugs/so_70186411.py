"""Keras shows NaN loss when using custom softplus activation function

library  Keras, TensorFlow 2
symptom  the loss is nan with a softplus written by hand
kind     input scale
defect   raw pixels from 0 to 255, so the exponential in the softplus becomes infinite
fix      the pixels are divided by 255
data     same, 10,000 images of MNIST
"""
from realbugs.kit import *


def my_softplus(z):
    return keras.ops.log(keras.ops.exp(z) + 1)


def program(fixed, run):
    (x, y), (xv, yv) = images("mnist", 10000, 1000)
    x, xv = x.astype(np.float32), xv.astype(np.float32)
    if fixed:
        x, xv = x / 255, xv / 255
    model = Sequential([
        Input((28, 28)),
        layers.Flatten(),
        layers.Dense(16, activation=my_softplus),
        layers.Dense(16, activation="relu"),
        layers.Dense(10, activation="softmax"),
    ])
    model.compile(optimizer="rmsprop", loss="sparse_categorical_crossentropy")
    run.fit(model, x, y, epochs=20, batch_size=512, probe=xv, score=lambda: accuracy(output(model, xv), yv))
