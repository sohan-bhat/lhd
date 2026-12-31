"""Keras model accuracy not improving

library  Keras
symptom  the model predicts 79 for every player, and the accuracy stays near 6 percent
kind     input scale
defect   raw stats from 50 to 99 into sigmoid layers with l2 weight decay, SGD and the mean absolute error
fix      scaled stats, relu layers, no weight decay, Adam at 0.001 and the mean squared error
data     stand-in, 8,000 generated players with six stats, without the position column that gives nan
"""
from realbugs.kit import *


def players(count):
    """Six stats near the rating of each player, and ratings from 64 to 99 with a mean of 79."""
    rng = np.random.default_rng(0)
    rating = np.clip(rng.normal(79, 6, count).round(), 64, 99)
    stats = np.clip((rating[:, None] + rng.normal(0, 6, (count, 6))).round(), 50, 99)
    return split(stats, rating, 0.2)


def program(fixed, run):
    (x, y), (xv, yv) = players(8000)
    if fixed:
        mean, std = x.mean(axis=0), x.std(axis=0)
        x, xv = (x - mean) / std, (xv - mean) / std
    activation = "relu" if fixed else "sigmoid"
    decay = None if fixed else keras.regularizers.L2(0.01)
    model = Sequential([
        Input(shape=(6,)),
        layers.Dense(64, kernel_regularizer=decay),
        layers.Activation(activation),
        layers.Dense(64, kernel_regularizer=decay, activation=activation),
        layers.Dropout(0.3),
        layers.Dense(32, kernel_regularizer=decay, activation=activation),
        layers.Dense(1, activation="linear"),
    ])
    if fixed:
        model.compile(loss="mean_squared_error", optimizer=keras.optimizers.Adam(learning_rate=0.001))
    else:
        rate = keras.optimizers.schedules.InverseTimeDecay(0.01, decay_steps=1, decay_rate=1e-6)
        sgd = keras.optimizers.SGD(learning_rate=rate, momentum=0.9, nesterov=True)
        model.compile(loss="mean_absolute_error", optimizer=sgd)
    run.watch(model, xv, lambda: minus_error(output(model, xv), yv))
    for epoch in run.epochs(10):
        model.fit(x, y[:, None], epochs=5, batch_size=128, shuffle=True, verbose=0, callbacks=[run.batches()])
