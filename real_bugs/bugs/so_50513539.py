"""Cannot reproduce results with Keras

library  Keras
symptom  the loss stays at 7.36 and the accuracy at 0.54 in a second training of the same network
kind     start weights
defect   the default start weights can end in a network that learns nothing
fix      random_uniform as the kernel_initializer of the hidden layers
data     same, 341 of the 569 rows of the breast cancer table, in a shuffled order for a balanced score
"""
from realbugs.kit import *


def program(fixed, run):
    (x, y), (xv, yv) = table("breast_cancer", 0.4)
    start = "random_uniform" if fixed else "glorot_uniform"
    model = Sequential([
        Input((30,)),
        layers.Dense(15, activation="relu", kernel_initializer=start),
        layers.Dense(15, activation="relu", kernel_initializer=start),
        layers.Dense(15, activation="relu", kernel_initializer=start),
        layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(loss="binary_crossentropy", optimizer="rmsprop")
    run.fit(model, x, y[:, None], epochs=20, batch_size=50,
            probe=xv, score=lambda: binary_accuracy(output(model, xv), yv))
