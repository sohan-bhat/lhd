"""NAN values with SGD optimizer in Keras for regression NN

library  Keras, TensorFlow 2
symptom  every prediction is nan after the first step
kind     optimizer
defect   SGD on a regression without limits on the output, so the gradients explode
fix      Adam in place of SGD
data     stand-in, 4,000 rows with 50 raw columns from 0 to 60 and a target from 50 to 150
"""
from realbugs.kit import *


def program(fixed, run):
    (x, y), (xv, yv) = numbers(5000, 50, scale=30, shift=30, test=0.2)
    y, yv = 100 + 50 * y, 100 + 50 * yv
    model = Sequential([
        Input((50,)),
        layers.Dense(300, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(300, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(500, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(400, activation="relu"),
        layers.Dense(1, activation="linear"),
    ])
    if fixed:
        opt = keras.optimizers.Adam()
    else:
        decay = keras.optimizers.schedules.InverseTimeDecay(0.001, decay_steps=1, decay_rate=1e-6)
        opt = keras.optimizers.SGD(learning_rate=decay)
    model.compile(loss="mse", optimizer=opt)
    run.fit(model, x, y, epochs=10, batch_size=32, probe=xv, score=lambda: minus_error(output(model, xv), yv))
