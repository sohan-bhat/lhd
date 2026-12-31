"""CNN model accuracy is not improving

library  Keras, TensorFlow 2
symptom  the accuracy goes from 0.16 to 0.18 in 200 epochs and never higher
kind     learning rate
defect   a learning rate of 0.01 for Adam is too high
fix      a learning rate of 0.001
data     stand-in, 1,500 generated images of 10x100 voltages of up to 36 volts from 6 devices
"""
from realbugs.kit import *


def voltages(count):
    """Ten rows of 100 voltages for each image, where the voltage falls by another curve for each device."""
    rng = np.random.default_rng(0)
    y = rng.integers(0, 6, count)
    depth, speed = np.array([2, 4, 6, 3, 5, 7])[y], np.array([10, 10, 10, 40, 40, 40])[y]
    fall = depth[:, None, None] * (1 - np.exp(-np.arange(100) / speed[:, None, None]))
    start = 33 + rng.normal(size=(count, 1, 1)) + rng.normal(size=(count, 10, 1)) * 0.3
    x = np.minimum(start - fall + rng.normal(size=(count, 10, 100)) * 0.2, 36)
    return x[..., None].astype(np.float32), y


def program(fixed, run):
    x, y = voltages(2000)
    x = x / 36
    x, y, xv, yv = x[:1500], y[:1500], x[1500:], y[1500:]
    model_2 = Sequential([
        Input((10, 100, 1)),
        layers.Conv2D(filters=3, kernel_size=3, strides=1, padding="same", activation="relu", kernel_initializer="normal"),
        layers.MaxPool2D(pool_size=2),
        layers.Conv2D(6, 3, padding="same", activation="relu", kernel_initializer="normal"),
        layers.MaxPool2D(pool_size=2),
        layers.Conv2D(12, 3, padding="same", activation="relu", kernel_initializer="normal"),
        layers.MaxPool2D(pool_size=2),
        layers.Flatten(),
        layers.Dense(72, activation="relu", kernel_initializer="normal"),
        layers.Dense(6, activation="softmax"),
    ])
    opt = keras.optimizers.Adam(learning_rate=0.001 if fixed else 0.01)
    model_2.compile(optimizer=opt, loss="sparse_categorical_crossentropy")
    # Each of the 15 recorded epochs holds 13 of about 200 passes over the images.
    run.fit(model_2, np.tile(x, (13, 1, 1, 1)), np.tile(y, 13), batch_size=128, epochs=15,
            probe=xv, score=lambda: accuracy(output(model_2, xv), yv))
