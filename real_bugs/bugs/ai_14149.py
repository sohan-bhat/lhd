"""Why do I get a straight line as an output from a neural network?

library  Keras
symptom  the predicted value is the same for every row of the test set
kind     learning rate
defect   a learning rate of 0.1 for Adam that falls only by a factor of 0.9
fix      a lower learning rate at the start, here 0.001
data     stand-in, 6,000 rows of 10 standardized columns, with 20 epochs instead of 500
"""
from realbugs.kit import *


def program(fixed, run):
    (x, y), (xv, yv) = numbers(8000, 10, scale=3 ** 0.5)
    model = Sequential([
        Input((10,)),
        layers.Dropout(0.2),
        layers.Dense(units=512, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(units=256, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(units=128, activation="relu"),
        layers.Dense(units=128, activation="relu"),
        layers.Dense(units=1),
    ])
    model.compile(loss="mean_squared_error", optimizer=keras.optimizers.Adam(learning_rate=0.001 if fixed else 0.1))
    reduce_lr = keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.9, patience=10, min_lr=0.0001)
    run.fit(model, x, y, epochs=20, batch_size=128, callbacks=[reduce_lr], validation_split=0.1,
            probe=xv, score=lambda: minus_error(output(model, xv), yv))
