"""Create a square function estimator with Keras

library  Keras
symptom  all outputs are between 0 and 1, although the targets go from 3 to 103
kind     last activation
defect   a sigmoid on the output of a regression
fix      a linear output
data     same, the square plus 3 for the 201 numbers from minus 10 to 10, and the 1,000 epochs of the post
"""
from realbugs.kit import *


def program(fixed, run):
    numbers = np.arange(-100, 101) / 10
    (x, y), (xv, yv) = split(numbers[:, None], numbers ** 2 + 3)
    model = Sequential([
        Input((1,)),
        layers.Dense(5, activation="sigmoid"),
        layers.Dense(1, activation="linear" if fixed else "sigmoid"),
    ])
    model.compile(loss="mean_squared_error", optimizer="sgd")
    run.watch(model, xv, lambda: minus_error(output(model, xv), yv))
    for epoch in run.epochs(10):
        model.fit(x, y, epochs=100, batch_size=len(x), verbose=0, callbacks=[run.batches()])
