"""Why does my loss value start at approximately -10,000 and my accuracy not improve?

library  Keras
symptom  the loss stays around minus 10,000 and the accuracy at about 2 percent
kind     labels
defect   targets of up to 163, 2,000 and 2,014 for sigmoid outputs, which end at 1
fix      each target column scaled to the range from 0 to 1
data     stand-in, 2,000 generated rows of sparse positive features with three targets in the post's ranges
scale    1,024 features and 256 and 128 units, which is everything before the last layer divided by 4
"""
from realbugs.kit import *

LOW, HIGH = np.array([1, 1, 2007]), np.array([163, 2000, 2014])


def rows(count=2500):
    """Three hidden numbers from 0 to 1 give the targets and, mixed with noise, the features."""
    rng = np.random.default_rng(0)
    z = rng.random((count, 3))
    signal = (z - 0.5) @ rng.normal(size=(3, 1024)) * 4 + rng.normal(size=(count, 1024)) * 0.5
    return np.maximum(signal - 1.2, 0).astype(np.float32), np.rint(LOW + z * (HIGH - LOW)).astype(np.float32)


def program(fixed, run):
    x, y = rows()
    x, y, xv, yv = x[:2000], y[:2000], x[2000:], y[2000:]
    if fixed:
        y = (y - LOW) / (HIGH - LOW)
    model = Sequential()
    model.add(Input((1024,)))
    model.add(layers.Dense(256, activation="relu"))
    model.add(layers.Dropout(0.2))
    model.add(layers.Dense(128, activation="relu"))
    model.add(layers.Dropout(0.2))
    model.add(layers.Dense(3, activation="sigmoid"))
    rate = keras.optimizers.schedules.InverseTimeDecay(0.01, decay_steps=1, decay_rate=1e-6)
    sgd = keras.optimizers.SGD(learning_rate=rate, momentum=0.9, nesterov=True)
    model.compile(loss="binary_crossentropy", optimizer=sgd)

    def score():
        out = output(model, xv)
        return minus_error(LOW + out * (HIGH - LOW) if fixed else out, yv)

    run.fit(model, x, y, batch_size=20, epochs=15, probe=xv, score=score)
