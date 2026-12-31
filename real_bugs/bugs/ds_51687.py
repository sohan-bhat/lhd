"""Feature scaling worsens performance?

library  Keras
symptom  the network fails completely on (x-50)^2 when x is divided by 100
kind     labels
defect   x is scaled and y is not, so the small start weights have to grow for targets of up to 2,500
fix      y is scaled to the range from 0 to 1 too
data     same, the generator of the post with 10,000 new rows for each of the 50 epochs
"""
from realbugs.kit import *


def g(X):
    return (X - 50) ** 2


def program(fixed, run):
    size = 2500 if fixed else 1
    nn_value = Sequential([Input((1,))])
    for nb in [20, 15, 15, 15, 15]:
        nn_value.add(layers.Dense(nb, kernel_initializer="normal", activation="elu"))
    nn_value.add(layers.Dense(1, kernel_initializer="normal"))
    nn_value.compile(loss="mean_squared_error", optimizer="adam")
    x = np.arange(0, 101, 1).reshape(-1, 1)
    run.watch(nn_value, x / 100, lambda: minus_error(output(nn_value, x / 100) * size, g(x)))
    for epoch in run.epochs(10):
        for _ in range(5):  # 5 of the 50 epochs of the post
            X_train = np.random.uniform(0, 100, (10000, 1))
            y_train = g(X_train) / size
            nn_value.fit(X_train / 100, y_train, batch_size=128, verbose=0, callbacks=[run.batches()])
