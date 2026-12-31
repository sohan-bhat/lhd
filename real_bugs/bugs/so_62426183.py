"""Tensorflow 2 LSTM model doesn't learn using a Sequence

library  Keras, TensorFlow 2.2
symptom  with the Sequence the model does not learn and predicts the average of the real signal
kind     data order
defect   every batch holds samples that follow each other in time
fix      every sample of a batch comes from a random place in a random flight
data     stand-in, 8 generated flights with two slow input signals and one output signal, 5 steps per window
"""
from realbugs.kit import *


def flights(rng, count):
    """Windows of 5 steps with two signals from -1 to 1, and the third signal at the last step."""
    t = np.arange(804)
    x, y = [], []
    for _ in range(count):
        period, start = rng.uniform(200, 1200, (2, 2, 1)), rng.uniform(0, 2 * np.pi, (2, 2, 1))
        first, second = np.sin(2 * np.pi * t / period + start).mean(axis=1)
        signals = np.stack([first, second], axis=1) + rng.normal(0, 0.02, (804, 2))
        x.append(np.lib.stride_tricks.sliding_window_view(signals, 5, axis=0).transpose(0, 2, 1))
        y.append((0.6 * first - 0.4 * second)[4:, None])
    return np.concatenate(x).astype(np.float32), np.concatenate(y).astype(np.float32)


def program(fixed, run):
    rng = np.random.default_rng(0)
    (x, y), (xv, yv) = flights(rng, 8), flights(rng, 2)
    model = Sequential([
        Input(shape=(5, 2)),
        layers.LSTM(100, kernel_regularizer=keras.regularizers.L2(1e-3), bias_regularizer=keras.regularizers.L2(1e-4)),
        layers.Dropout(0.2),
        layers.BatchNormalization(),
        layers.Dense(1, activation="tanh"),
    ])
    model.compile(optimizer="adam", loss="mse")
    run.watch(model, xv, lambda: minus_error(output(model, xv), yv))
    for epoch in run.epochs(10):
        if fixed:
            batches = np.random.randint(len(x), size=(200, 32))
        else:  # Keras takes the batches of a Sequence in a random order
            batches = np.random.permutation(np.arange(len(x)).reshape(200, 32))
        for rows in batches:
            model.train_on_batch(x[rows], y[rows])
            run.batch()
