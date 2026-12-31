"""How to deal with a constant value as an output from neural network?

library  Keras
symptom  the prediction is the same constant value for all rows of the test set
kind     learning rate
defect   a learning rate of 0.1 for Adam is too high
fix      a learning rate of 0.005
data     stand-in, 7,500 generated rows with 12 standardized features and a smooth target
"""
from realbugs.kit import *


def program(fixed, run):
    (x, y), (xv, yv) = numbers(10000, 12, scale=3 ** 0.5)
    model = Sequential([
        Input((12,)),
        layers.Dense(units=512, activation="relu"),
        layers.Dropout(0.2),
        layers.Dense(units=512, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(units=256, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(units=128, activation="relu"),
        layers.Dense(units=128, activation="relu"),
        layers.Dense(units=1),
    ])
    adam = keras.optimizers.Adam(learning_rate=0.005 if fixed else 0.1)
    model.compile(loss="mean_squared_error", optimizer=adam)
    reduce_lr = keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.9, patience=10, min_lr=0.0001)
    run.fit(model, x, y[:, None], epochs=20, batch_size=128, callbacks=[reduce_lr], validation_split=0.1,
            probe=xv, score=lambda: minus_error(output(model, xv), yv))
