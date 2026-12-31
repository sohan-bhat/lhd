"""Why can't I use softmax in regression task for probabilities?

library  Keras
symptom  the loss does not change at all between epochs
kind     last activation
defect   a softmax on the single output, which is always 1
fix      a sigmoid on the single output
data     stand-in, 6,000 generated rows with 20 columns of whole numbers and a probability as the target
"""
from realbugs.kit import *


def program(fixed, run):
    rng = np.random.default_rng(0)
    x = rng.integers(0, 5, (8000, 20))
    y = 1 / (1 + np.exp((x - 2) @ rng.normal(0, 0.3, 20)))
    (x, y), (xv, yv) = split(x.astype(np.float32), y)
    model = Sequential([
        Input((20,)),
        layers.Dense(64, activation="relu"),
        layers.Dense(1, activation="sigmoid" if fixed else "softmax"),
    ])
    model.compile(optimizer=keras.optimizers.Adam(), loss="mse")
    run.fit(model, x, y[:, None], batch_size=32, epochs=10, probe=xv, score=lambda: minus_error(output(model, xv), yv))
