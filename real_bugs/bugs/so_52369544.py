"""Model not converge (loss not decrease)

library  Keras
symptom  the loss stays at 4.9206 and the accuracy at 0.6947 after the first epoch
kind     input scale
defect   the input holds raw bytes from 0 to 255
fix      the input is divided by 255
data     stand-in, 9,000 rows of 128 bytes in 5 classes, with 68 percent of the rows in one class
"""
from realbugs.kit import *


def rows():
    """Bytes where all rows share one profile, like the printed rows of the post."""
    rng = np.random.default_rng(0)
    y = rng.choice(5, 9000, p=[0.09, 0.08, 0.68, 0.08, 0.07])
    x = rng.uniform(20, 235, 128) + rng.normal(size=(5, 128))[y] * 35 + rng.normal(size=(9000, 128)) * 25
    return split(np.clip(x, 0, 255).round(), y, 1 / 3)


def program(fixed, run):
    (x, y), (xv, yv) = rows()
    if fixed:
        x, xv = x / 255, xv / 255
    model = Sequential([Input((128,)), layers.Dense(64, activation="tanh"), layers.Dense(5, activation="softmax")])
    rate = keras.optimizers.schedules.InverseTimeDecay(0.001, decay_steps=1, decay_rate=1e-6)
    model.compile(optimizer=keras.optimizers.SGD(rate, momentum=0.9, nesterov=True), loss="categorical_crossentropy")
    run.fit(model, x, one_hot(y, 5), epochs=10, batch_size=32, probe=xv, score=lambda: accuracy(output(model, xv), yv))
