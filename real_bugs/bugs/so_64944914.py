"""My deep learning model is not training. How do I make it train?

library  Keras
symptom  the validation loss hovers around the same region, and the validation accuracy never changes
kind     learning rate
defect   a learning rate of 0.1 for Adam
fix      a learning rate of 0.0001
data     stand-in, 1,024 generated road images with raw pixels and a steering angle, with 960 steps
scale    56x56 images instead of 160x320, and all filters and units divided by 8
"""
from realbugs.kit import *


def roads(rng, count):
    """Images of a road that bends with the steering angle, which lies between -1 and 1."""
    angle = np.clip(rng.normal(0, 0.3, count), -1, 1)
    row, col = np.mgrid[0:56, 0:56] / 55
    middle = 0.5 + 0.8 * angle[:, None, None] * (1 - row)
    gray = np.where(np.abs(col - middle) < 0.1 + 0.2 * row, 90, 170) + rng.normal(0, 15, (count, 56, 56))
    return np.repeat(np.clip(gray, 0, 255)[..., None], 3, axis=3).astype(np.float32), angle.astype(np.float32)


def program(fixed, run):
    rng = np.random.default_rng(0)
    x, y = roads(rng, 1024)
    xv, yv = roads(rng, 256)
    model = Sequential([Input(shape=(56, 56, 3))])
    for filters in (4, 32, 64):
        model.add(layers.Conv2D(filters=filters, kernel_size=3, padding="valid"))
        model.add(layers.MaxPooling2D(pool_size=(3, 3)))
        model.add(layers.Activation("relu"))
    model.add(layers.Dropout(0.25))
    model.add(layers.Flatten())
    for units in (64, 32, 16):
        model.add(layers.Dense(units))
        model.add(layers.Activation("relu"))
        model.add(layers.Dropout(0.25))
    model.add(layers.Dense(1))
    rate = keras.optimizers.schedules.ExponentialDecay(
        initial_learning_rate=0.0001 if fixed else 0.1, decay_steps=10000, decay_rate=0.9)
    model.compile(loss=keras.losses.Huber(delta=0.5), optimizer=keras.optimizers.Adam(learning_rate=rate))
    run.watch(model, xv, lambda: minus_error(output(model, xv), yv))
    for epoch in run.epochs(15):
        model.fit(x, y, epochs=2, batch_size=32, verbose=0, callbacks=[run.batches()])
