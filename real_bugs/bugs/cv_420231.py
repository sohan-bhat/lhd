"""Effect of rescaling of inputs on loss for a simple neural network

library  Keras
symptom  the loss stays between 13.05 and 12.92 for 5 epochs, against 0.30 with scaled inputs
kind     input scale
defect   raw pixels from 0 to 255 saturate the softmax from the start
fix      pixels divided by 255
data     same, 10,000 images of Fashion-MNIST for 15 epochs in place of 60,000 for 5 epochs
"""
from realbugs.kit import *


def program(fixed, run):
    (x, y), (xv, yv) = images("fashion_mnist", 10000, 1000)
    x, xv = x.astype(np.float32), xv.astype(np.float32)
    if fixed:
        x, xv = x / 255.0, xv / 255.0
    model = Sequential([
        Input((28, 28)),
        layers.Flatten(),
        layers.Dense(128, activation="relu"),
        layers.Dense(10, activation="softmax"),
    ])
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy")
    run.fit(model, x, y, epochs=15, batch_size=32, probe=xv, score=lambda: accuracy(output(model, xv), yv))
