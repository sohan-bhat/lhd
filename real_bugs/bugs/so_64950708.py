"""Keras predict only working for one set of variables

library  Keras, TensorFlow 2
symptom  most trained networks predict 0 for every row, and one predicts values from 0.0056 to 0.0081
kind     hidden activation
defect   relu on all layers and on the output, so units die and the output stays at 0
fix      LeakyReLU with an alpha of 0.05 in place of relu
data     stand-in, 7,200 rows with 8 positive columns, both epochs of the post in 15 parts
"""
from realbugs.kit import *


def program(fixed, run):
    (x, y), (xv, yv) = numbers(9600, 8, scale=100, shift=130)
    x, xv = x / 255, xv / 255
    y, yv = 1.75 + 0.5 * y, 1.75 + 0.5 * yv
    network = Sequential([Input((8,))])
    for units in (8, 6, 6, 4, 1):
        if fixed:
            network.add(layers.Dense(units))
            network.add(layers.LeakyReLU(negative_slope=0.05))
        else:
            network.add(layers.Dense(units, activation="relu"))
    network.compile("adam", loss="mse")
    run.watch(network, xv, lambda: minus_error(output(network, xv) * 255, yv))
    order = np.concatenate([np.random.permutation(7200) for _ in range(2)])
    for epoch in run.epochs(15):
        rows = order[(epoch - 1) * 960:epoch * 960]
        network.fit(x[rows], y[rows] / 255, batch_size=32, verbose=0, callbacks=[run.batches()])
