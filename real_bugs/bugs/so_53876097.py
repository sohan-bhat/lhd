"""Keras model doesn't learn at all

library  Keras
symptom  the weights are exactly the same before and after the training
kind     last activation
defect   a softmax on a single output always gives 1
fix      a sigmoid on the last layer
data     stand-in, 10,000 whole numbers from minus 5 to 5 with the sign as the label
"""
from realbugs.kit import *


def program(fixed, run):
    feature = np.random.default_rng(0).choice([-5, -4, -3, -2, -1, 1, 2, 3, 4, 5], (12000, 1, 1)).astype(float)
    (x, y), (xv, yv) = split(feature, (feature[:, 0, 0] > 0).astype(float), 1 / 6)
    model = Sequential([
        Input((1, 1)),
        layers.Dense(10, activation="relu"),
        layers.Dropout(0.2),
        layers.Dense(10, activation="relu"),
        layers.Dropout(0.2),
        layers.Flatten(),
        layers.Dense(1, activation="sigmoid" if fixed else "softmax"),
    ])
    model.compile(loss="binary_crossentropy", optimizer="adam")
    run.watch(model, xv, lambda: binary_accuracy(output(model, xv), yv))
    for epoch in run.epochs(10):
        model.fit(x, y, batch_size=1024, epochs=5, verbose=0, callbacks=[run.batches()])
