"""Why is my loss function increasing with each epoch?

library  Keras
symptom  the loss grows from 451 to 13,164,500,484,096 in 20 epochs, then to inf and NaN
kind     learning rate
defect   the default learning rate of 0.01 for SGD is too large for inputs up to 20
fix      a learning rate of 0.0001
data     same, the 20 numbers of the post with half of each number as the target
"""
from realbugs.kit import *


def program(fixed, run):
    xs = np.arange(1.0, 21.0)[:, None]
    ys = xs / 2
    xv = np.arange(1.5, 26.0)[:, None]
    model = Sequential([Input(shape=(1,)), layers.Dense(units=1)])
    model.compile(optimizer=keras.optimizers.SGD(learning_rate=0.0001 if fixed else 0.01), loss="mean_squared_error")
    run.watch(model, xv, lambda: minus_error(output(model, xv), xv / 2))
    for epoch in run.epochs(20):
        model.fit(xs, ys, epochs=25, verbose=0, callbacks=[run.batches()])
