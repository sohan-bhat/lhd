"""Keras - unable to reduce loss between epochs

library  Keras
symptom  the loss stays at 3.4855 and the accuracy at 0.7837 in every epoch
kind     learning rate
defect   a learning rate of 0.1 with a momentum of 0.9 is too high
fix      a learning rate of 0.001
data     stand-in, 1,600 images of frogs and airplanes from CIFAR-10 with 78 percent in one class
scale    images of 64x64 for 100x100, and all filters and units of the Keras example divided by 4
"""
from realbugs.kit import *


def two_classes(x, y, count):
    frogs, planes = np.flatnonzero(y == 6), np.flatnonzero(y == 0)
    most = int(count * 0.78)
    pick = np.random.default_rng(0).permutation(np.concatenate([frogs[:most], planes[:count - most]]))
    return x[pick].repeat(2, 1).repeat(2, 2).astype(np.float32) / 255, one_hot(y[pick] == 0, 2)


def program(fixed, run):
    (x, y), (xv, yv) = images("cifar10", 20000, 4000)
    (x, y), (xv, yv) = two_classes(x, y, 1600), two_classes(xv, yv, 400)
    model = Sequential([
        Input((64, 64, 3)),
        layers.Conv2D(8, 3, activation="relu"),
        layers.Conv2D(8, 3, activation="relu"),
        layers.MaxPooling2D(2),
        layers.Dropout(0.25),
        layers.Conv2D(16, 3, activation="relu"),
        layers.Conv2D(16, 3, activation="relu"),
        layers.MaxPooling2D(2),
        layers.Dropout(0.25),
        layers.Flatten(),
        layers.Dense(64, activation="relu"),
        layers.Dropout(0.5),
        layers.Dense(2),
        layers.Activation("softmax"),
    ])
    rate = keras.optimizers.schedules.InverseTimeDecay(0.001 if fixed else 0.1, 1, 1e-6)
    sgd = keras.optimizers.SGD(learning_rate=rate, momentum=0.9, nesterov=True)
    model.compile(loss="categorical_crossentropy", optimizer=sgd)
    run.fit(model, x, y, batch_size=32, epochs=12, probe=xv, score=lambda: accuracy(output(model, xv), yv))
