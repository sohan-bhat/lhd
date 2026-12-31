"""Which neural network can approximate the function $y = x^2 + b$?

library  Keras, TensorFlow 2
symptom  the loss and the validation loss stay high and the predictions are wrong
kind     hidden activation
defect   the hidden layers have no activation, so the network can only be linear
fix      relu in the hidden layers
data     same, the generator of the post with 100 rows and all 1,000 epochs
"""
from realbugs.kit import *


def create_test_data(rng, count):
    data = rng.integers(1, 5, (count, 2)) * np.arange(count)[:, None] + 10.0
    labels = data[:, 0] + data[:, 1] ** 2
    order = rng.permutation(count)
    return data[order], labels[order]


def program(fixed, run):
    data, labels = create_test_data(np.random.default_rng(0), 100)
    factor = 1 / data.max()
    data, labels = data * factor, labels * factor
    data, labels = data - data.mean(), labels - labels.mean()
    x, y, xv, yv = data[:75], labels[:75, None], data[75:], labels[75:, None]
    activation = "relu" if fixed else None
    model = Sequential([
        Input((2,)),
        layers.Dense(2, activation=activation),
        layers.Dense(64, activation=activation),
        layers.Dense(32, activation=activation),
        layers.Dense(1),
    ])
    model.compile(loss="mse", optimizer=keras.optimizers.Adam(learning_rate=0.01))
    run.watch(model, xv, lambda: minus_error(output(model, xv), yv))
    for epoch in run.epochs(10):
        model.fit(x, y, epochs=100, batch_size=32, verbose=0, callbacks=[run.batches()])
