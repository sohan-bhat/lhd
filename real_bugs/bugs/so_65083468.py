"""How to create a simple model to output the double of input value?

library  Keras, TensorFlow 2
symptom  the model compiles but does not learn to double the input in 10 epochs
kind     last activation
defect   relu on the single output gives a gradient of 0, and the training has only 10 epochs
fix      no activation on the output and 100 epochs
data     same, the 20 rows of the post, also for the score, with 30 steps for every epoch of the post
"""
from realbugs.kit import *


def program(fixed, run):
    x = np.arange(1, 21).reshape(-1, 1).astype(np.float32)
    y = 2 * x
    model = Sequential([Input((1,)), layers.Dense(units=1, activation=None if fixed else "relu")])
    model.compile(optimizer="adam", loss="mse")
    # Ten recorded epochs hold the 10 epochs of the post or the 100 epochs of the fix, and one batch holds all 20 rows.
    steps = 300 if fixed else 30
    run.fit(model, np.tile(x, (steps, 1)), np.tile(y, (steps, 1)), batch_size=20, shuffle=False, epochs=10,
            probe=x, score=lambda: minus_error(output(model, x), y))
