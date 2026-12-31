"""Optimising Keras CNN

library  Keras, TensorFlow 2
symptom  the loss stops falling at a certain value and the accuracy does not rise
kind     last activation
defect   no activation on the last layer with categorical_crossentropy, and a softmax on a hidden layer
fix      a softmax on the last layer only
data     stand-in, 1,920 generated pictures of 120 classes, where each class has a pair of colors
scale    pictures of 32x32, and all filters and hidden units divided by 2
"""
from realbugs.kit import *


def leaky(x):
    return keras.activations.leaky_relu(x, negative_slope=0.3)


def pictures(rng, colors, count):
    y = np.arange(count) % 120
    rows, columns = np.mgrid[:32, :32]
    a, b, size = rng.uniform(10, 22, (3, count, 1, 1))
    inside = (rows - a) ** 2 + (columns - b) ** 2 < (size / 2 + 3) ** 2
    x = np.where(inside[..., None], colors[y, 0][:, None, None], colors[y, 1][:, None, None])
    return np.clip(x + rng.normal(0, 20, x.shape), 0, 255).astype(np.float32) / 255, y


def program(fixed, run):
    rng = np.random.default_rng(0)
    colors = rng.uniform(0, 255, (120, 2, 3))
    (x, y), (xv, yv) = pictures(rng, colors, 1920), pictures(rng, colors, 960)
    model = Sequential([
        Input((32, 32, 3)),
        layers.Conv2D(4, (2, 2), activation=leaky),
        layers.Conv2D(8, (2, 2), activation=leaky),
        layers.Conv2D(16, (2, 2), activation=leaky),
        layers.MaxPooling2D(2, 2),
        layers.Conv2D(20, (2, 2), activation=leaky),
        layers.Conv2D(28, (2, 2), activation=leaky),
        layers.Conv2D(32, (2, 2), activation=leaky),
        layers.MaxPooling2D(2, 2),
        layers.Conv2D(48, (2, 2), activation=leaky),
        layers.Conv2D(64, (2, 2), activation=leaky),
        layers.MaxPooling2D(2, 2),
        layers.Flatten(),
        layers.Dense(8, activation=None if fixed else "softmax"),
        layers.Dense(120, activation="softmax" if fixed else None),
    ])
    model.compile(optimizer=keras.optimizers.SGD(learning_rate=0.01), loss="categorical_crossentropy")
    run.watch(model, xv, lambda: accuracy(output(model, xv), yv))
    for epoch in run.epochs(15):
        model.fit(x, one_hot(y, 120), batch_size=32, epochs=2, verbose=0, callbacks=[run.batches()])
