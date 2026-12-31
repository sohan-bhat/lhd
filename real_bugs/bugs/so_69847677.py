"""Neural network model from Keras not increasing in accuracy

library  Keras
symptom  the accuracy remains constant at 51.88 percent
kind     dropout or normalization
defect   a dropout of 0.5 after each of the three hidden layers is too much
fix      a dropout of 0.2, while the batch size of the answer belongs to a loader that fit does not use
data     stand-in, 160 rows of 4 numbers from 16 generated peptide families, with two equal classes
"""
from realbugs.kit import *


def peptides():
    """Word vectors around one center for each family, and every second family is a therapeutic one."""
    rng = np.random.default_rng(0)
    family = np.arange(1160) % 16
    x = rng.normal(0, 0.5, (16, 4))[family] + rng.normal(0, 0.1, (1160, 4))
    return x.astype(np.float32), (family % 2).astype(np.float32)[:, None]


def program(fixed, run):
    x, y = peptides()
    x, xv, y, yv = x[:160], x[160:], y[:160], y[160:]
    rate = 0.2 if fixed else 0.5
    model = Sequential([
        Input(shape=(4,)),
        layers.Dense(64, activation="relu"),
        layers.Dropout(rate),
        layers.Dense(16, activation="relu"),
        layers.Dropout(rate),
        layers.Dense(12, activation="relu"),
        layers.Dropout(rate),
        layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(loss="binary_crossentropy", optimizer="adam")
    # 1,000 epochs, as in the post
    run.fit(model, np.tile(x, (50, 1)), np.tile(y, (50, 1)), epochs=20, batch_size=64, probe=xv,
            score=lambda: binary_accuracy(output(model, xv), yv))
