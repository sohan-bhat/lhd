"""1D convolution network giving constant output

library  TensorFlow 1, rebuilt in Keras
symptom  the output is almost identical for all test samples
kind     last activation
defect   a tanh on the output of a regression, and inputs and targets that are not standardized
fix      a linear output, and inputs and targets with a mean of 0 and a deviation of 1
data     stand-in, 1,500 rows of 40 measurements scaled to 0 to 1, with a skewed target scaled to -1 to 1
"""
from realbugs.kit import *


def program(fixed, run):
    rng = np.random.default_rng(0)
    x = rng.normal(size=(2000, 40))
    y = np.exp(x @ rng.normal(size=40) / 12)
    x, y = [(a - a.min(axis=0)) / (a.max(axis=0) - a.min(axis=0)) for a in (x, y)]
    (x, y), (xv, yv) = split(x, 2 * y - 1)
    mean, std = (y.mean(), y.std()) if fixed else (0, 1)
    if fixed:
        x, xv = [(a - x.mean(axis=0)) / x.std(axis=0) for a in (x, xv)]
    model = Sequential([
        Input((40,)),
        layers.Reshape((40, 1)),
        layers.Conv1D(24, 4, strides=2, padding="same", activation="relu"),
        layers.AveragePooling1D(2, strides=2, padding="same"),
        layers.Conv1D(32, 2, strides=2, padding="same", activation="relu"),
        layers.AveragePooling1D(2, strides=2, padding="same"),
        layers.Flatten(),
        layers.Dropout(0.3),
        layers.Dense(1, activation=None if fixed else "tanh"),
    ])
    rate = keras.optimizers.schedules.ExponentialDecay(0.01, 1000, 0.1)
    optimizer = keras.optimizers.RMSprop(learning_rate=rate, rho=0.9, momentum=0.9, epsilon=1e-10)
    optimizer.build(model.trainable_variables)
    for average in optimizer._velocities:  # TensorFlow 1 starts these averages at 1
        average.assign(np.ones(average.shape))
    model.compile(loss="mean_squared_error", optimizer=optimizer)
    run.watch(model, xv, lambda: minus_error(output(model, xv) * std + mean, yv))
    for epoch in run.epochs(15):
        model.fit(x, (y - mean) / std, epochs=20, batch_size=250, verbose=0, callbacks=[run.batches()])
