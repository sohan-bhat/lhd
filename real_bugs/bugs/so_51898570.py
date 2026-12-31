"""Accuracy doesn't change over all epochs with multi-class classification

library  Keras
symptom  training accuracy stays at 0.5022 and validation accuracy at 0.4942 for 100 epochs
kind     input scale
defect   the input columns are not normalized
fix      the mean of each column is subtracted and the result is divided by the standard deviation
data     stand-in, 5,158 rows of 160 columns in mixed units with 11 classes, half of the rows in one class
"""
from realbugs.kit import *


def samples():
    rng = np.random.default_rng(0)
    y = rng.choice(11, 5158, p=[0.5] + [0.05] * 10)
    x = rng.normal(size=(11, 160))[y] * 0.3 + rng.normal(size=(5158, 160)) + rng.uniform(0, 5, 160)
    return split(x * 10 ** rng.uniform(-1, 4, 160), y, 0.1)


def program(fixed, run):
    (x, y), (xv, yv) = samples()
    if fixed:
        mean, std = x.mean(0), x.std(0) + 1e-10
        x, xv = (x - mean) / std, (xv - mean) / std
    model = Sequential([
        Input((160,)),
        layers.Dense(64, kernel_initializer="random_normal", activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(32, kernel_initializer="random_normal", activation="relu"),
        layers.BatchNormalization(),
        layers.Dense(11, kernel_initializer="random_normal", activation="softmax"),
    ])
    model.compile(loss="categorical_crossentropy", optimizer=keras.optimizers.Adam(learning_rate=0.01))
    run.fit(model, x, one_hot(y, 11), epochs=12, batch_size=32, probe=xv,
            score=lambda: accuracy(output(model, xv), yv))
