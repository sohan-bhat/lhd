"""Can't get Keras TimeseriesGenerator to train LSTM but can train DNN

library  Keras
symptom  the loss of the LSTM stays at 687 for ten epochs, while a dense network reaches 0.1
kind     labels
defect   the generator pairs every input with the target of the next row
fix      the targets move down by one row, so every input meets the target of the same row
data     same, uniform numbers from minus 10 to 10 and two targets from a simple rule, with 3,000 steps
"""
from realbugs.kit import *


def program(fixed, run):
    x = np.random.default_rng(0).uniform(-10.0, 10.0, 6000).astype(np.float32)
    target = np.stack([np.where(x > 0, x * x, x * -0.5), np.where(x < 0, x * x * -1, -x * 0.5)], axis=1)
    x = x[:, None, None]
    y = target[:4800] if fixed else target[1:4801]
    small = keras.regularizers.L1L2(l1=1e-5, l2=1e-4)
    model = Sequential([
        Input((1, 1)),
        layers.LSTM(10, activation="relu", kernel_regularizer=small),
        layers.Dense(10, activation="relu", kernel_regularizer=small),
        layers.Dense(2),
    ])
    model.compile(optimizer="adam", loss=keras.losses.MeanSquaredError())
    run.fit(model, x[:4800], y, epochs=10, batch_size=16, probe=x[4801:],
            score=lambda: minus_error(output(model, x[4801:]), target[4801:]))
