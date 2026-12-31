"""Keras model not training layers, validation accuracy always 0.5

library  Keras
symptom  training accuracy stays within 0.02 of 0.5, and validation accuracy is exactly 0.5 at every epoch
kind     learning rate
defect   a learning rate of 0.1 for Adam
fix      a low learning rate close to 0, here 0.001
data     stand-in, 800 generated photos of concrete with a crack in half of the photos
scale    images of 64x64 with a first stride of 1, not 224x224 with 4, and all filters and units divided by 16
"""
from realbugs.kit import *


def surfaces(count=1000):
    rng = np.random.default_rng(0)
    y = np.arange(count) % 2
    row, column = np.mgrid[:64, :64] - 31.5
    angle, offset, width = [rng.uniform(low, high, (count, 1, 1)) for low, high in ((0, np.pi), (-12, 12), (2, 3))]
    crack = np.abs(row * np.cos(angle) + column * np.sin(angle) - offset) < width
    x = rng.normal(170, 5, (count, 1, 1)) + rng.normal(0, 10, (count, 64, 64)) - 100 * crack * y.reshape(-1, 1, 1)
    return x.clip(0, 255).astype("float32")[..., None].repeat(3, axis=3), y


def program(fixed, run):
    (x, y), (xv, yv) = split(*surfaces(), 0.2)
    x, xv = x / 255, xv / 255
    model = Sequential([
        Input((64, 64, 3)),
        layers.Conv2D(6, 11, activation="relu"),
        layers.MaxPooling2D(2),
        layers.Conv2D(16, 11, activation="relu"),
        layers.MaxPooling2D(2),
        layers.Conv2D(24, 3, activation="relu"),
        layers.Conv2D(24, 3, activation="relu"),
        layers.Conv2D(16, 3, activation="relu"),
        layers.MaxPooling2D(2),
        layers.Flatten(),
        layers.Dense(256, activation="relu"),
        layers.Dropout(0.4),
        layers.Dense(256, activation="relu"),
        layers.Dropout(0.4),
        layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(optimizer=keras.optimizers.Adam(0.001 if fixed else 0.1), loss="binary_crossentropy")
    run.watch(model, xv, lambda: binary_accuracy(output(model, xv), yv))
    for epoch in run.epochs(10):
        model.fit(x, y, epochs=2, batch_size=64, verbose=0, callbacks=[run.batches()])
