"""Model gives same output, accuracy, loss for all inputs (keras)

library  Keras
symptom  the loss stays at 1.0467 and every image gets the same output
kind     last activation
defect   a softmax on a single output is always 1
fix      a tanh output, which matches the range of the steering angle from -1 to 1
data     stand-in, 1,024 generated road images with raw pixels and a steering angle from -1 to 1
scale    36x36 images instead of 64x64, and filters and units after the first layer divided by 4
"""
from realbugs.kit import *


def roads(rng, count):
    """Images of a road that bends with the steering angle."""
    angle = np.clip(rng.normal(0, 0.2, count), -1, 1)
    row, col = np.mgrid[0:36, 0:36] / 35
    middle = 0.5 + angle[:, None, None] * (1 - row)
    gray = np.where(np.abs(col - middle) < 0.1 + 0.2 * row, 90, 170) + rng.normal(0, 15, (count, 36, 36))
    return np.repeat(np.clip(gray, 0, 255)[..., None], 3, axis=3).astype(np.float32), angle.astype(np.float32)


def program(fixed, run):
    rng = np.random.default_rng(0)
    x, y = roads(rng, 1024)
    xv, yv = roads(rng, 256)
    model = Sequential([Input(shape=(36, 36, 3)), layers.Rescaling(1 / 127.5, offset=-1.0)])
    model.add(layers.Conv2D(3, 1, activation="elu"))
    for filters in (8, 16, 32):
        model.add(layers.Conv2D(filters, 3, activation="elu"))
        model.add(layers.Conv2D(filters, 3, activation="elu"))
        model.add(layers.MaxPooling2D(2, strides=2))
        model.add(layers.Dropout(0.5))
    model.add(layers.Flatten())
    model.add(layers.Dense(128, activation="elu"))
    model.add(layers.Dense(16, activation="elu"))
    model.add(layers.Dense(4, activation="elu"))
    model.add(layers.Dense(1, activation="tanh" if fixed else "softmax"))
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=0.0001), loss="mean_squared_error")
    run.fit(model, x, y, epochs=10, batch_size=256, probe=xv, score=lambda: minus_error(output(model, xv), yv))
