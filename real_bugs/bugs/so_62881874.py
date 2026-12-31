"""Tensorflow linear model returns nan

library  Keras, TensorFlow 2
symptom  the prediction and both weights are nan with the numbers from -10 to 25
kind     loss
defect   the squared error grows without end on inputs of up to 24
fix      the mean absolute error as the loss
data     same, the 35 numbers of the post, and numbers between these for the score
"""
from realbugs.kit import *


def gen_vals(x):
    return x * 2 - 2


def program(fixed, run):
    x = np.arange(-10, 25, dtype=np.float32).reshape(-1, 1)
    xv = np.arange(-9.5, 24, dtype=np.float32).reshape(-1, 1)
    model = Sequential([
        Input((1,)),
        layers.Dense(units=1),
    ])
    model.compile(optimizer="sgd", loss="mae" if fixed else "mean_squared_error")
    run.watch(model, xv, lambda: minus_error(output(model, xv), gen_vals(xv)))
    for epoch in run.epochs(15):
        model.fit(x, gen_vals(x), epochs=33, verbose=0, callbacks=[run.batches()])
