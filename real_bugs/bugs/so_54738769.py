"""Why is my loss in Keras not changing when training my model?

library  Keras
symptom  the loss is 0.4945 in every epoch, with every optimizer and every number of layers
kind     last activation
defect   a softmax on a single output is always 1
fix      a sigmoid output, because a loss of 0.4945 for an output of 1 means labels of 0 and 1
data     stand-in, 7,500 generated rows with 18 raw columns from about 40 down to 0.0004 and two classes
"""
from realbugs.kit import *


def program(fixed, run):
    units = np.geomspace(10, 0.0001, 18)
    (x, y), (xv, yv) = classes(10000, 18, scale=units, shift=4 * units)
    model = Sequential([
        Input((18,)),
        layers.Dense(18, activation="tanh"),
        layers.Dense(36, activation="relu"),
        layers.Dense(72, activation="relu"),
        layers.Dense(72, activation="relu"),
        layers.Dense(32, activation="relu"),
        layers.Dense(16, activation="relu"),
        layers.Dense(1, activation="sigmoid" if fixed else "softmax"),
    ])
    model.compile(loss="mean_squared_error", optimizer="adam")
    run.fit(model, x, y, epochs=15, batch_size=35, probe=xv, score=lambda: binary_accuracy(output(model, xv), yv))
