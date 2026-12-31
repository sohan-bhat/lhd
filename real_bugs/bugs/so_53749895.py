"""Building a model on Keras correctly

library  Keras
symptom  predictions such as [1, 0, 0], and the loss does not change at all
kind     last activation
defect   a softmax for three separate values from 0 to 1, and a relu that can lose the gradient
fix      a sigmoid output, a tanh hidden layer, and Adam in place of SGD
data     stand-in, 2,000 raw gray images with a blurred spot of three sizes from 0 to 1
scale    images of 64x64 instead of 424x424
"""
from realbugs.kit import *


def blurred(rows, rng):
    labels = rng.uniform(0, 1, (rows, 3))
    size, length, width = labels.T[:, :, None, None]
    row, column = np.mgrid[-32:32, -32:32]
    spot = np.exp(-(row / (3 + 12 * length)) ** 2 / 2 - (column / (3 + 12 * width)) ** 2 / 2)
    pictures = 40 + (40 + 150 * size) * spot + rng.normal(0, 5, (rows, 64, 64))
    return pictures.clip(0, 255).round().reshape(rows, -1).astype(np.float32), labels.astype(np.float32)


def program(fixed, run):
    rng = np.random.default_rng(0)
    x, y = blurred(2000, rng)
    xv, yv = blurred(500, rng)
    model = Sequential([
        Input((64 * 64,)),
        layers.Dense(32),
        layers.Activation("tanh" if fixed else "relu"),
        layers.Dense(3, activation="sigmoid" if fixed else "softmax"),
    ])
    rate = keras.optimizers.schedules.InverseTimeDecay(0.01, 1, 1e-6)
    sgd = keras.optimizers.SGD(learning_rate=rate, momentum=0.9, nesterov=True)
    model.compile(loss="mean_squared_error", optimizer="adam" if fixed else sgd)
    run.fit(model, x, y, epochs=20, batch_size=32, validation_split=0.2, probe=xv,
            score=lambda: minus_error(output(model, xv), yv))
