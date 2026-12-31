"""My NN has less than 1% accuracy rate, what's wrong with my model/dataset?

library  Keras
symptom  the best accuracy is 0.0025, while a linear regression reaches an R2 of 0.97 on the same data
kind     last activation
defect   a sigmoid on the output, which cannot reach targets such as 106
fix      a relu on the output
data     stand-in, 8,000 generated rows with 44 raw columns, all rows in one batch, and no early stop
"""
from realbugs.kit import *


def rows(count):
    """Columns that fall from about 95 to 0 with more and more zeros, and a target that is nearly linear."""
    rng = np.random.default_rng(0)
    x = np.linspace(95, 0, 44) * rng.uniform(0.5, 1.5, (count, 1)) + rng.normal(0, 8, (count, 44))
    x = np.where(rng.random((count, 44)) < np.linspace(0, 0.9, 44), 0, x).clip(0).round()
    return x, x @ rng.uniform(0, 0.19, 44) + rng.normal(0, 3, count)


def program(fixed, run):
    (x, y), (xv, yv) = split(*rows(10000), 0.2)
    model = Sequential([
        Input((44,)),
        layers.Dense(44, activation="relu"),
        layers.Dense(50, activation="relu"),
        layers.Dense(50, activation="relu"),
        layers.Dense(1, activation="relu" if fixed else "sigmoid"),
    ])
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=0.0001), loss="mean_squared_error")
    run.watch(model, xv, lambda: minus_error(output(model, xv), yv))
    for epoch in run.epochs(10):
        model.fit(x, y[:, None], batch_size=len(x), epochs=10, verbose=0, callbacks=[run.batches()])
