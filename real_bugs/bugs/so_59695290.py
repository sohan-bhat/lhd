"""Python NN - Trying to create face classification ( diffrentiate between diffrent faces ) but getting poor results

library  Keras
symptom  the accuracy is 25 percent instead of the expected 90 percent
kind     batch or epochs
defect   the network is trained for only one epoch
fix      15 epochs
data     stand-in, 1,200 raw images of seven CIFAR-10 classes in place of the faces of seven persons
scale    32x32 images instead of 150x150
"""
from realbugs.kit import *


def seven_classes(x, y, count):
    rows = y[:, 0] < 7
    return x[rows][:count].astype(np.float32), y[rows][:count]


def program(fixed, run):
    train, held_out = images("cifar10", 2000, 2000)
    (x, y), (xv, yv) = seven_classes(*train, 1200), seven_classes(*held_out, 1000)
    model = Sequential([Input(shape=(32, 32, 3))])
    for filters in (16, 32, 64):
        model.add(layers.Conv2D(filters, (3, 3), activation="relu"))
        model.add(layers.MaxPooling2D(2, 2))
    model.add(layers.Flatten())
    model.add(layers.Dense(1024, activation="relu"))
    model.add(layers.Dense(7, activation="softmax"))
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy")
    run.watch(model, xv, lambda: accuracy(output(model, xv), yv))
    for epoch in run.epochs(15):
        # With the bug, a recorded epoch is a fifteenth of the single epoch of the post.
        rows = slice(None) if fixed else slice(80 * epoch - 80, 80 * epoch)
        model.fit(x[rows], y[rows], epochs=1, batch_size=20, verbose=0, callbacks=[run.batches()])
