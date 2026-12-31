"""Binary crossentropy doesn't work in tensorflow

library  Keras
symptom  the loss stays at 0.0016, and the largest predicted value is 0.0009
kind     loss
defect   binary_crossentropy for a softmax with one unit for each place of the error
fix      categorical_crossentropy
data     stand-in, 4,800 grids of sensor values with one error in each, where no signal is -1
scale    grids of 40x40 instead of 80x80, and 38x38 outputs instead of 78x78
"""
from realbugs.kit import *

SIZE = 38
CELLS = np.stack(np.divmod(np.arange(SIZE * SIZE), SIZE), axis=1)


def sensors(count):
    """The signal is 1 at the place of the error, falls with the distance, and ends after 12 cells."""
    rng = np.random.default_rng(0)
    place = rng.integers(0, SIZE * SIZE, count)
    row, col = np.divmod(np.arange(1600), 40)
    distance = np.hypot(row - 1 - CELLS[place, :1], col - 1 - CELLS[place, 1:])
    signal = np.clip(np.exp(-distance / 8) + rng.normal(size=distance.shape) * 0.03, 0, 1)
    return np.where(distance < 12, signal, -1).astype(np.float32), place


def program(fixed, run):
    x, place = sensors(5800)
    x, xv, y, yv = x[:4800], x[4800:], one_hot(place[:4800], SIZE * SIZE), place[4800:]
    model1 = Sequential([
        Input((1600,)),
        layers.Flatten(),
        layers.Dense(1024, activation="relu"),
        layers.Dense(512, activation="relu"),
        layers.Dense(256, activation="relu"),
        layers.Dense(128, activation="relu"),
        layers.Dense(64, activation="relu"),
        layers.Dense(32, activation="relu"),
        layers.Dense(16, activation="relu"),
        layers.Dense(SIZE * SIZE, activation="softmax"),
    ])
    model1.compile(optimizer="adam", loss="categorical_crossentropy" if fixed else "binary_crossentropy")
    far = np.linalg.norm(CELLS[yv][:, None] - CELLS[None], axis=2)

    def score():
        """Minus the mean distance in cells from the error, weighted with the predicted values."""
        return -(output(model1, xv) * far).sum(axis=1).mean()

    run.watch(model1, xv, score)
    for epoch in run.epochs(15):  # 3 passes over the data as in the post
        part = slice((epoch - 1) % 5 * 960, (epoch - 1) % 5 * 960 + 960)
        model1.fit(x[part], y[part], verbose=0, callbacks=[run.batches()])
