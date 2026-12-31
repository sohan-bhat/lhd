"""0.1 accuracy on MNIST fashion dataset following official Tensorflow/Keras tutorial

library  Keras, TensorFlow 1.10
symptom  the accuracy stays between 0.15 and 0.20 and the loss near 13
kind     input scale
defect   raw pixels from 0 to 255 go into the network
fix      all pixels divided by 255
data     same, 10,000 images of Fashion-MNIST
"""
from realbugs.kit import *


def program(fixed, run):
    (x, y), (xv, yv) = images("fashion_mnist", 10000, 1000)
    x, xv = x.astype(np.float32), xv.astype(np.float32)
    if fixed:
        x, xv = x / 255, xv / 255
    model = Sequential([
        Input(shape=(28, 28)),
        layers.Flatten(),
        layers.Dense(128, activation="relu"),
        layers.Dense(10, activation="softmax"),
    ])
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy")
    run.fit(model, x, y, epochs=10, probe=xv, score=lambda: accuracy(output(model, xv), yv))
