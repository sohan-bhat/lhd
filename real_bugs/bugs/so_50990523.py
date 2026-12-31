"""How to design a Tensorflow Js model for a single output MLP?

library  TensorFlow.js, rebuilt in Keras
symptom  the model does not converge, and the loss is null in every step
kind     learning rate
defect   a learning rate of 0.1 is too high for the size of the training values
fix      inputs and targets scaled to the range from 0 to 1, and targets with a second dimension
data     stand-in, 500 generated rows with three columns from 0 to 100 and a target of up to about 300
"""
from realbugs.kit import *


def program(fixed, run):
    rng = np.random.default_rng(0)
    x = rng.uniform(0, 100, (500, 3))
    y = x @ [1.5, 0.5, 1.0] + rng.normal(0, 5, 500)
    (x, y), (xv, yv) = split(x, y, 0.2)
    top = 1
    if fixed:
        x, xv, top = x / 100, xv / 100, y.max()
        y = y[:, None] / top
    model = Sequential([
        Input(shape=(3,)),
        layers.Dense(10, kernel_initializer="glorot_normal"),
        layers.Dense(1, kernel_initializer="glorot_normal"),
    ])
    model.compile(loss="mean_squared_error", optimizer=keras.optimizers.SGD(learning_rate=0.1))
    run.fit(model, x, y, epochs=10, batch_size=10, probe=xv,
            score=lambda: minus_error(output(model, xv) * top, yv))
