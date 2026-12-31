"""model predicts NaN

library  TensorFlow.js, rebuilt in Keras
symptom  the prediction for the input 10 and 50 is NaN
kind     optimizer
defect   the updates of SGD grow with inputs up to 40 until all weights are NaN
fix      the Adam optimizer
data     same, the 8 rows of the post, and the next 4 rows of the same rule for the score
"""
from realbugs.kit import *


def program(fixed, run):
    n = np.arange(1, 13, dtype=np.float32)
    x, y = np.stack([n, 5 * n], axis=1), n[:, None]
    x, xv, y, yv = x[:8], x[8:], y[:8], y[8:]
    model = Sequential([
        Input(shape=(2,)),
        layers.Dense(2, kernel_initializer="glorot_normal"),
        layers.Dense(64, kernel_initializer="glorot_normal"),
        layers.Dense(1, kernel_initializer="glorot_normal"),
    ])
    model.compile(loss="mean_squared_error", optimizer="adam" if fixed else keras.optimizers.SGD(learning_rate=0.01))
    # 100 epochs of one step, as in the post
    run.fit(model, np.tile(x, (5, 1)), np.tile(y, (5, 1)), epochs=20, batch_size=8, shuffle=False, probe=xv,
            score=lambda: minus_error(output(model, xv), yv))
