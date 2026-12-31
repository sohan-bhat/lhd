"""Getting pretty bad accuracy using CNN Model in Keras

library  Keras
symptom  the accuracy is 15 percent for 7 classes
kind     hidden activation
defect   a softmax in the dense layer with 142 units, and a sigmoid on the output for 7 classes
fix      a relu in this dense layer, a softmax on the output, and random horizontal flips
data     stand-in, 1,214 images of 7 Fashion-MNIST classes with three equal color channels from 0 to 1
scale    48x48 images instead of 100x100, and all filters and units before the last layer divided by 13
"""
from realbugs.kit import *


def seven_classes(x, y, count):
    """The first 7 classes, enlarged to 56x56 and cut to the middle 48x48 pixels."""
    rows = np.flatnonzero(y < 7)[:count]
    large = x[rows].repeat(2, axis=1).repeat(2, axis=2)[:, 4:52, 4:52]
    return np.stack([large] * 3, axis=-1).astype(np.float32) / 255, one_hot(y[rows], 7)


def program(fixed, run):
    train, held_out = images("fashion_mnist", 2500, 1000)
    (x, y), (xv, yv) = seven_classes(*train, 1214), seven_classes(*held_out, 500)
    # This is the last program of the post, with relu in the convolutions and 7 outputs.
    model = Sequential([Input(shape=(48, 48, 3))])
    for _ in range(4):
        model.add(layers.Conv2D(15, (3, 3), activation="relu"))
        model.add(layers.MaxPool2D(2, 2))
    model.add(layers.Flatten())
    model.add(layers.Dense(11, activation="relu" if fixed else "softmax"))
    model.add(layers.Dense(7, activation="softmax" if fixed else "sigmoid"))
    model.compile(loss="categorical_crossentropy", optimizer="adam")
    run.watch(model, xv, lambda: accuracy(output(model, xv), yv))
    for epoch in run.epochs(10):
        mirror = np.random.random((len(x), 1, 1, 1)) < (0.5 if fixed else 0)
        model.fit(np.where(mirror, x[:, :, ::-1], x), y, batch_size=32, verbose=0, callbacks=[run.batches()])
