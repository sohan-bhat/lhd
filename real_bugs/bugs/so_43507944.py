"""Keras component selection in loss calculation

library  Keras
symptom  the loss gets to zero with one output, but with a second output no training is possible
kind     loss
defect   the custom loss selects the first output with an index, and the gradient is wrong
fix      a matrix product with a column of 1 and 0 selects the first output
data     same, 1,000 rows of 5 random numbers from the generator of the post
"""
from realbugs.kit import *


def program(fixed, run):
    data = np.random.default_rng(0).normal(size=(1250, 5))
    # Old Keras gives a target with one number per row the shape (rows, 1).
    (x, y), (xv, yv) = split(data, data[:, 1:2], 0.2)
    model = Sequential([
        Input((5,)),
        layers.Dense(10, activation="linear"),
        layers.Dense(2, activation="linear"),
    ])

    def loss(x, y):
        first = keras.ops.matmul(y, np.float32([[1.0], [0.0]])) if fixed else y[:, 0]
        return keras.ops.mean(keras.ops.square(x - first))

    model.compile(optimizer="adam", loss=loss)
    run.watch(model, xv, lambda: minus_error(output(model, xv)[:, 0], yv))
    for epoch in run.epochs(20):
        model.fit(x, y, epochs=5, batch_size=32, verbose=0, callbacks=[run.batches()])
