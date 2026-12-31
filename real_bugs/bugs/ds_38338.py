"""Xor gate accuracy improvement

library  Keras
symptom  the accuracy stays at about 75 percent with every network and optimizer
kind     labels
defect   bottom_right[1] changes the sign of one row, so the points of class 1 stay in the area of class 0
fix      the sign of the second column is changed in place of the second row
data     same, the generator of the post with 2,500 points per corner, and correct points for the score
"""
from realbugs.kit import *


def points(rng, count, fixed):
    top_right, top_left, bottom_right, bottom_left = [rng.random((count, 2)) for _ in range(4)]
    top_left[:, 0] *= -1
    if fixed:
        bottom_right[:, 1] *= -1
    else:
        bottom_right[1] *= -1
    # The post never stores bottom_left * -1, so these points stay in the top right in both versions.
    x = np.concatenate((top_right, top_left, bottom_right, bottom_left)).astype(np.float32)
    return x, np.repeat([0, 1, 1, 0], count).reshape(-1, 1).astype(np.float32)


def program(fixed, run):
    rng = np.random.default_rng(0)
    (x, y), (xv, yv) = points(rng, 2500, fixed), points(rng, 1000, True)
    cut = int(len(x) * 0.67)
    model = Sequential([
        Input((2,)),
        layers.Dense(64, activation="tanh", kernel_initializer="normal"),
        layers.Dropout(0.2),
        layers.Dense(32, activation="tanh", kernel_initializer="normal", kernel_constraint=keras.constraints.MaxNorm(3)),
        layers.Dropout(0.2),
        layers.Dense(16, activation="tanh", kernel_initializer="normal", kernel_constraint=keras.constraints.MaxNorm(3)),
        layers.Dense(1, activation="sigmoid", kernel_initializer="normal"),
    ])
    model.compile(loss="binary_crossentropy", optimizer=keras.optimizers.Adam(), metrics=["binary_accuracy"])
    slower = keras.callbacks.ReduceLROnPlateau(monitor="val_binary_accuracy", patience=10, factor=0.5, min_lr=0.00001)
    train = np.tile(x[:cut], (3, 1)), np.tile(y[:cut], (3, 1))  # three passes in every recorded epoch
    run.fit(model, *train, batch_size=200, epochs=20, validation_data=(x[cut:], y[cut:]), callbacks=[slower],
            probe=xv, score=lambda: binary_accuracy(output(model, xv), yv))
