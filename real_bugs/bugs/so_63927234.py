"""Tensorflow model validation accuracy not increasing

library  Keras
symptom  the validation accuracy stays at 0.5 for 10 epochs
kind     batch or epochs
defect   50 images with a batch size of 32 give one training step per epoch
fix      a batch size of 1, which gives 50 steps per epoch
data     stand-in, 50 images of frogs and ships from CIFAR-10 with random horizontal flips
scale    32x32 images instead of 299x299
"""
from realbugs.kit import *


def frogs_and_ships(x, y, count):
    rows = np.flatnonzero(np.isin(y[:, 0], (6, 8)))[:count]
    return x[rows].astype(np.float32) / 255, (y[rows, 0] == 8).astype(np.float32)


def flipped(x, y, size):
    """Endless shuffled batches in which half of the images are mirrored."""
    while True:
        order = np.random.permutation(len(x))
        for start in range(0, len(x), size):
            rows = order[start:start + size]
            mirror = np.random.random((len(rows), 1, 1, 1)) < 0.5
            yield np.where(mirror, x[rows][:, :, ::-1], x[rows]), y[rows]


def program(fixed, run):
    train, held_out = images("cifar10", 1000, 3000)
    (x, y), (xv, yv) = frogs_and_ships(*train, 50), frogs_and_ships(*held_out, 400)
    model = Sequential([Input(shape=(32, 32, 3))])
    for filters in (16, 32, 64, 64):
        model.add(layers.Conv2D(filters, (3, 3), padding="same", activation="relu"))
        model.add(layers.MaxPooling2D(pool_size=(2, 2), padding="same"))
    model.add(layers.Flatten())
    model.add(layers.Dense(512, activation="relu"))
    model.add(layers.Dropout(0.5))
    model.add(layers.Dense(1, activation="sigmoid"))
    model.compile(loss="binary_crossentropy", optimizer="rmsprop")
    batch_size = 1 if fixed else 32
    batches = flipped(x, y, batch_size)
    run.watch(model, xv, lambda: binary_accuracy(output(model, xv), yv))
    for epoch in run.epochs(10):
        for step in range(50 // batch_size):
            model.train_on_batch(*next(batches))
            run.batch()
