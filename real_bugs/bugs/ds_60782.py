"""Classifying Letters using CNN - Help

library  Keras
symptom  the accuracy stays at 0 with every number of epochs and every batch size
kind     last activation
defect   no activation on the last layer with sparse_categorical_crossentropy, and raw pixels
fix      a sigmoid output and pixels from 0 to 1
data     stand-in, 2,800 generated 32x32 gray signs of 62 classes with three strokes per class
"""
from realbugs.kit import *


def signs(count):
    rng = np.random.default_rng(0)
    ends = rng.uniform(6, 26, (62, 3, 2, 2))
    grid = np.stack(np.mgrid[:32, :32], -1).reshape(-1, 1, 2)
    x, y = np.zeros((count, 1024)), rng.integers(0, 62, count)
    for i in range(count):
        strokes = ends[y[i]] + rng.normal(0, 0.7, (3, 2, 2)) + rng.uniform(-3, 3, 2)
        a, way = strokes[:, 0], strokes[:, 1] - strokes[:, 0]
        t = np.clip(((grid - a) * way).sum(-1) / (way ** 2).sum(-1), 0, 1)[..., None]
        gap = np.sqrt(((grid - a - t * way) ** 2).sum(-1)).min(1)
        x[i] = 255 * np.clip(gap - 1, 0, 1)
    return split(x.reshape(-1, 32, 32, 1), y, 0.2)


def program(fixed, run):
    (x, y), (xv, yv) = signs(3500)
    if fixed:
        x, xv = x / 255, xv / 255
    inputs = Input(shape=(32, 32, 1))
    conv1 = layers.Conv2D(32, (3, 3))(inputs)
    pool1 = layers.MaxPooling2D(pool_size=(2, 2))(conv1)
    drop1 = layers.Dropout(0.5)(pool1)
    conv2 = layers.Conv2D(64, (3, 3))(drop1)
    pool2 = layers.MaxPooling2D(pool_size=(2, 2))(conv2)
    drop2 = layers.Dropout(0.5)(pool2)
    flatten = layers.Flatten()(drop2)
    fully_connected = layers.Dense(512, activation="relu")(flatten)
    outputs = layers.Dense(62, activation="sigmoid" if fixed else None)(fully_connected)
    model = Model(inputs=inputs, outputs=outputs)
    model.compile(loss="sparse_categorical_crossentropy", optimizer="adam")
    run.fit(model, x, y, epochs=10, validation_split=0.3, probe=xv, score=lambda: accuracy(output(model, xv), yv))
