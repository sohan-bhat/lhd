"""Use "keras code" (Tensorflow) and the result is "loss: nan"

library  Keras, TensorFlow 2.13
symptom  the loss is nan from the first epoch on
kind     input scale
defect   the raw input columns have values of up to about 2,000,000, so the weights grow until the loss is nan
fix      each input column is scaled to the range from 0 to 1
data     stand-in, 842 generated training rows with date, time and point in the units of the post
"""
from realbugs.kit import *


def points(count=1053):
    """Rows such as date 1216, time 1811412 and point 8142211, where a later time gives more points."""
    rng = np.random.default_rng(0)
    date = rng.integers(1216, 1232, count)
    time = rng.integers(1000000, 2400000, count)
    point = 3.0e6 + 2.4 * time + 3.0e4 * (date - 1216) + rng.normal(0, 3.0e5, count)
    return split(np.stack([date, time], axis=1).astype(np.float64), point, 0.2)


def program(fixed, run):
    (a, b), (av, bv) = points()
    if fixed:
        low, high = a.min(axis=0), a.max(axis=0)
        a, av = (a - low) / (high - low), (av - low) / (high - low)
    model = Sequential([Input((2,)), layers.Dense(1, activation="linear")])
    model.compile(optimizer=keras.optimizers.SGD(learning_rate=1e-2), loss="mse")
    run.watch(model, av, lambda: minus_error(output(model, av), bv))
    for epoch in run.epochs(15):
        model.fit(a, b[:, None], epochs=5, batch_size=32, verbose=0, callbacks=[run.batches()])
