"""In a neural network with tensor input X, it seems there are times when it will never learn... Why?

library  Keras
symptom  with some start weights the loss stays at 225.9046 in all 500 epochs
kind     hidden activation
defect   relu on three hidden units and on the output, and far too few passes over the three rows
fix      elu on the hidden units, no activation on the output, and the rows repeated 10,000 times for 3 epochs
data     same, the three rows of the post, and points in between for the score
"""
from realbugs.kit import *


def f(x):
    return x[:, 0] * 3.141 + x[:, 1]


def program(fixed, run):
    x_train = np.array([[1, 2], [3, 4], [5, 6]], dtype=np.float32)
    points = np.linspace(1, 5, 41, dtype=np.float32)
    xv = np.stack([points, points + 1], axis=1)
    model = Sequential([
        Input(shape=(2,)),
        layers.Dense(units=3, activation="elu" if fixed else "relu"),
        layers.Dense(units=1, activation=None if fixed else "relu"),
    ])
    model.compile(loss="mean_squared_error", optimizer=keras.optimizers.Adam(learning_rate=0.1))
    run.watch(model, xv, lambda: minus_error(output(model, xv), f(xv)))
    # A recorded epoch is a tenth of the 500 epochs of the post, or of the 3 epochs with 30,000 rows
    # and the default batch size of 32 in the code of the answer.
    if fixed:
        x_train = np.tile(x_train, (3000, 1))
    y_train = f(x_train)[:, None]
    for epoch in run.epochs(10):
        model.fit(x_train, y_train, epochs=1 if fixed else 50, batch_size=32 if fixed else 1, verbose=0,
                  callbacks=[run.batches()])
