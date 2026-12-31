"""Layer Counting with Keras Deep Learning

library  Keras
symptom  the accuracy is 0, and the network learns nothing until the training stops after the second epoch
kind     input scale
defect   raw images and raw counts, a relu on the output, and SGD with a learning rate of 0.01
fix      images and counts scaled from 0 to 1, a sigmoid output, and Adam with a learning rate of 0.001
data     stand-in, 200 generated images with 1 to 8 layers, without the early stop, which the answer also removes
scale    images of 96x24 instead of 1200x100
"""
from realbugs.kit import *


def stacks(count):
    """Bright images with one dark line across the image for each layer, and the number of lines."""
    rng = np.random.default_rng(0)
    x, y = rng.normal(190, 15, (count, 1, 96, 24)), rng.integers(1, 9, count)
    for image, number in zip(x, y):
        for row in rng.choice(np.arange(2, 94, 6), number, replace=False) + rng.integers(0, 3, number):
            image[0, row:row + 2] -= 120
    return x.clip(0, 255).round(), y[:, None].astype(np.float32)


def program(fixed, run):
    x, y = stacks(300)
    (x, y), (xv, yv) = split(x, y, 1 / 3)
    size = 1
    if fixed:
        x, xv, size = x / 255, xv / 255, y.max()
        optimizer = keras.optimizers.Adam(learning_rate=0.001)
    else:
        rate = keras.optimizers.schedules.InverseTimeDecay(0.01, decay_steps=1, decay_rate=1e-6)
        optimizer = keras.optimizers.SGD(learning_rate=rate, momentum=0.9, nesterov=True)
    model = Sequential([
        Input((1, 96, 24)),
        layers.Conv2D(32, 5, activation="relu", data_format="channels_first"),
        layers.MaxPooling2D(pool_size=(2, 2), data_format="channels_first"),
        layers.Conv2D(64, 5, activation="relu", data_format="channels_first"),
        layers.MaxPooling2D(pool_size=(2, 2), data_format="channels_first"),
        layers.Flatten(),
        layers.Dense(1, activation="sigmoid" if fixed else "relu"),
    ])
    model.compile(optimizer=optimizer, loss="poisson")
    run.fit(model, x, y / size, batch_size=1, epochs=10, probe=xv, score=lambda: minus_error(output(model, xv) * size, yv))
