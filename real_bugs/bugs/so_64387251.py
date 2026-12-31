"""Train accuracy decreases with train loss

library  Keras
symptom  the training accuracy falls to 0.0758 while the loss falls to 0.00001
kind     last activation
defect   a linear activation on the last layer for binary_crossentropy
fix      a sigmoid on the last layer
data     same, the digits 0 and 1 of MNIST
scale    1,300 frozen units for 13,000, and 1,000 rows for 12,665
"""
from realbugs.kit import *


def program(fixed, run):
    (x, y), (xv, yv) = images("mnist", 10000, 2000)
    x, y = x[y < 2][:1000].reshape(-1, 784) / 255, y[y < 2][:1000]
    xv, yv = xv[yv < 2].reshape(-1, 784) / 255, yv[yv < 2]
    model = Sequential([
        Input((784,)),
        layers.Dense(1300, activation="relu", trainable=False),
        layers.Dense(1, activation="sigmoid" if fixed else "linear"),
    ])
    model.compile(loss="binary_crossentropy", optimizer="adam")
    run.watch(model, xv, lambda: binary_accuracy(output(model, xv), yv))
    for epoch in run.epochs(15):
        model.fit(x, y, batch_size=len(x), epochs=20, verbose=0, callbacks=[run.batches()])
