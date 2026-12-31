"""Why does training the exact same model sometimes work but other times not work?

library  Keras
symptom  the same program learns the identity in some runs and nothing at all in other runs
kind     last activation
defect   a relu on the single unit, which has no gradient after bad start weights
fix      a selu on the single unit
data     same, the 100 numbers from 0.01 to 1 and the 1,000 epochs of the post
"""
from realbugs.kit import *


def program(fixed, run):
    numbers = np.arange(1, 101)[:, None] * 0.01
    x, xv = numbers[:63], numbers[70:]  # 70 rows for the training, and the last tenth of these is for the validation
    model = Sequential([Input((1,)), layers.Dense(1, activation="selu" if fixed else "relu")])
    model.compile(loss="mse", optimizer="adam")
    run.watch(model, xv, lambda: minus_error(output(model, xv), xv))
    for epoch in run.epochs(10):
        model.fit(x, x, epochs=100, verbose=0, callbacks=[run.batches()])
