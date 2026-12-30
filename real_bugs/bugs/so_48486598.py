"""How to predict a function/table using Keras?

library  Keras
symptom  the predicted curve is a straight line that does not follow the function
kind     hidden activation
defect   all layers are linear, so the network can only fit a straight line
fix      a ReLU activation in the hidden layer with 5 units
data     same, the polynomial of the post from 0 to 10 in steps of 0.05
"""
from realbugs.kit import *


def polynomial(x):
    return 0.05 * (15.72807 * x - 7.273893 * x**2 + 1.4912 * x**3 - 0.1384615 * x**4 + 0.00474359 * x**5)


def program(fixed, run):
    x, xv = np.arange(0.0, 10.0, 0.05)[:, None], np.arange(0.025, 10.0, 0.05)[:, None]
    model = Sequential([
        Input(shape=(1,)),
        layers.Dense(1),
        layers.Dense(5, activation="relu" if fixed else None),
        layers.Dense(1, activation="linear"),
    ])
    model.compile(loss="mean_absolute_error", optimizer="adam")
    run.watch(model, xv, lambda: minus_error(output(model, xv), polynomial(xv)))
    for epoch in run.epochs(15):
        model.fit(x, polynomial(x), epochs=10, batch_size=10, verbose=0, callbacks=[run.batches()])
