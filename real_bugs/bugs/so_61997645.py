"""RNN model not learning anything

library  Keras
symptom  the validation loss stays at 0.5 and the validation accuracy at 0.5 in all 20 epochs
kind     last activation
defect   a softmax on a single output always gives 1
fix      a sigmoid output
data     same, the generator of the post with 5 random numbers from 1 to 9 per row
"""
from realbugs.kit import *


def rows(rng, count):
    """The answer is 1 when the first of the 5 numbers is odd."""
    x = rng.integers(1, 10, (count, 5, 1))
    return x.astype(np.float32), (x[:, 0, 0] % 2).astype(np.float32)


def program(fixed, run):
    rng = np.random.default_rng(0)
    (x, y), (xv, yv) = rows(rng, 168), rows(rng, 1000)
    model = Sequential([
        Input((5, 1)),
        layers.GRU(units=24, activation="relu", return_sequences=True, reset_after=False),
        layers.Dropout(rate=0.5),
        layers.GRU(units=12, activation="relu", reset_after=False),
        layers.Dropout(rate=0.5),
        layers.Dense(units=1, activation="sigmoid" if fixed else "softmax"),
    ])
    model.compile(optimizer="adam", loss="mse")
    # The score is the loss of the post, a squared error of the probability.
    run.fit(model, x, y, epochs=20, probe=xv, score=lambda: minus_error(output(model, xv), yv))
