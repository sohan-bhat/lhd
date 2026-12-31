"""keras LSTM poor prediction

library  Keras
symptom  the predictions are 89.7 to 90.3 for the values 95 to 99
kind     input scale
defect   raw values, so the test windows are larger than every value seen in training
fix      relative values, here the difference to the last value of each window
data     same, the numbers from 1 to 99 in windows of five
"""
from realbugs.kit import *


def program(fixed, run):
    a = np.arange(1, 100, dtype=np.float32)
    data_train, data_test = a[:89], a[89:]
    (x, y), (xv, yv) = [(np.stack([part[i:i + 5] for i in range(len(part) - 5)]), part[5:, None])
                        for part in (data_train, data_test)]
    base = 0
    if fixed:
        base = xv[:, -1:]
        x, y, xv = x - x[:, -1:], y - x[:, -1:], xv - base
    x, xv = x[:, :, None], xv[:, :, None]
    model = Sequential([
        Input((5, 1)),
        layers.LSTM(32, return_sequences=False),
        layers.Dense(1),
    ])
    model.compile(loss="mse", optimizer="adam")
    run.fit(model, x, y, epochs=20, shuffle=False, batch_size=1, probe=xv,
            score=lambda: minus_error(output(model, xv) + base, yv))
