"""Custom Data Generator for Keras LSTM with TimeSeriesGenerator

library  Keras
symptom  the training error jumps up and down and the network does not learn to predict
kind     data order
defect   fit_generator gives the windows of a plain generator in order, and shuffles only a Sequence
fix      a subclass of TimeseriesGenerator, which is a Sequence with shuffled windows
data     same, the numbers from 0 to 99 in windows of 4
"""
from realbugs.kit import *


def program(fixed, run):
    data = np.arange(100, dtype=np.float32).reshape(-1, 1)
    x = np.stack([data[i:i + 4] for i in range(96)])
    y = data[4:]
    input1 = Input(shape=(4, 1))
    lstm1 = layers.LSTM(100)(input1)
    hidden = layers.Dense(20, activation="relu")(lstm1)
    outputs = layers.Dense(1, activation="linear")(hidden)
    model = Model(inputs=input1, outputs=outputs)
    model.compile(loss="mse", optimizer="rmsprop")
    xv, yv = x[:-1] + 0.5, y[:-1] + 0.5
    order = np.concatenate([np.random.permutation(96) if fixed else np.arange(96) for _ in range(4)])
    run.watch(model, xv, lambda: minus_error(output(model, xv), yv))
    for epoch in run.epochs(10):
        rows = order[32 * epoch - 32:32 * epoch]
        model.fit(x[rows], y[rows], batch_size=1, epochs=1, shuffle=False, verbose=0, callbacks=[run.batches()])
