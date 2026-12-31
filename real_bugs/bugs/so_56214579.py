"""The model I built with 'tf.keras.Sequential()' doesn't work, why?

library  Keras
symptom  the loss stays at 12.9 and the accuracy at 0.199 for all epochs
kind     input scale
defect   the pixels from 0 to 255 are never scaled to the range from 0 to 1
fix      the images divided by 255
data     same, 10,000 rows of Fashion-MNIST, and 3,130 of the 9,375 steps
"""
from realbugs.kit import *


def program(fixed, run):
    (x, y), (xv, yv) = images("fashion_mnist", 10000, 2000)
    x, xv = [a.astype(np.float32) / (255 if fixed else 1) for a in (x, xv)]
    model = Sequential([
        Input((28, 28)),
        layers.Flatten(),
        layers.Dense(128, activation="relu"),
        layers.Dense(10, activation="softmax"),
    ])
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy")
    run.fit(model, x, y, epochs=10, probe=xv, score=lambda: accuracy(output(model, xv), yv))
