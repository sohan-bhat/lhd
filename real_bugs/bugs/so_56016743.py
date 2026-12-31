"""minimizing loss in tensorflow.js for feed forward neural network

library  TensorFlow.js, rebuilt in Keras
symptom  the loss stays at 0.18, also after 10,000 iterations
kind     last activation
defect   a sigmoid output for prices above 1, a learning rate of 0.5, and inputs only divided by the mean
fix      a linear output, a learning rate of 0.01, and inputs with a mean of 0 and a standard deviation of 1
data     stand-in, 4,500 generated houses with the columns, units and prices of the table in the post
"""
from realbugs.kit import *


def houses(rng, count):
    x = rng.normal([68600, 5.98, 6.99, 3.98, 36200], [10700, 0.99, 1.0, 1.23, 9900], (count, 5))
    return x, (x @ [21.5, 165000, 122000, 2200, 15.2] - 2640000 + rng.normal(0, 100000, count)).reshape(-1, 1)


def program(fixed, run):
    rng = np.random.default_rng(0)
    (xs, ys), (xv, yv) = houses(rng, 4500), houses(rng, 500)
    mean, deviation = xs.mean(0), xs.std(0)
    xs, xv = ((x - mean) / deviation if fixed else x / mean for x in (xs, xv))
    ys, yv = ys / 1000000, yv / 1000000
    model = Sequential([
        Input(shape=(5,)),
        layers.Dense(6, activation="sigmoid", kernel_initializer="glorot_normal"),
        layers.Dense(1, activation="linear" if fixed else "sigmoid", kernel_initializer="glorot_normal"),
    ])
    model.compile(optimizer=keras.optimizers.SGD(learning_rate=0.01 if fixed else 0.5), loss="mean_squared_error")
    # TensorFlow.js has no option batch_size, so the default of 32 counts
    run.fit(model, xs, ys, epochs=20, batch_size=32, probe=xv, score=lambda: minus_error(output(model, xv), yv))
