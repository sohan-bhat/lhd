"""Masking in LSTM with variable length input does not work

library  Keras
symptom  the prediction for 2, 3 and 4 is very far away from 5 after 1,000 epochs
kind     batch or epochs
defect   a batch size of 1 with one step in each epoch
fix      all 15 windows in one batch
data     same, the 15 windows of the three sequences of the post, in random order
scale    128 units in the LSTM layer instead of 1,024
"""
from realbugs.kit import *


def program(fixed, run):
    sequence = np.float32([1, 2, 3, 4, 5, 6, 0, 0, 0, 5, 6, 7, 0, 0, 11, 12, 13, 14])
    x = np.stack([sequence[i:i + 3] for i in range(15)])[:, :, None]
    y = sequence[3:, None]
    model = Sequential([
        Input((3, 1)),
        layers.Masking(mask_value=0.0),
        layers.LSTM(128, activation="relu"),
        layers.Dense(1),
    ])
    model.compile(optimizer="adam", loss="mse")
    run.watch(model, x, lambda: minus_error(output(model, x), y))
    for epoch in run.epochs(10):
        for step in range(100):
            rows = np.arange(15) if fixed else np.random.randint(15, size=1)
            model.train_on_batch(x[rows], y[rows])
            run.batch()
