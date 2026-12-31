"""Why do I fail to predict a linear equation (Y=2*x) with Keras?

library  Keras
symptom  the predictions for y = 2x have the form of a rectangle
kind     hidden activation
defect   the sigmoid layers give only numbers from 0 to 1, so the output is bounded
fix      relu in both hidden layers and the Adam optimizer
data     same, the 400 rows of the post, with 3,000 steps instead of 40,000
"""
from realbugs.kit import *


def program(fixed, run):
    x = np.arange(-100, 100, 0.5, dtype=np.float32)[:, None]
    y = x * 2
    xv = x + 0.25
    activation = "relu" if fixed else "sigmoid"
    model = Sequential([
        Input((1,)),
        layers.Dense(10),
        layers.Activation(activation),
        layers.Dense(20),
        layers.Activation(activation),
        layers.Dense(1),
    ])
    model.compile(loss="mean_squared_error", optimizer="adam" if fixed else "sgd")
    run.watch(model, xv, lambda: minus_error(output(model, xv), xv * 2))
    for epoch in run.epochs(15):
        model.fit(x, y, epochs=200, batch_size=len(x), verbose=0, callbacks=[run.batches()])
