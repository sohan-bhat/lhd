"""Bad performance with ReLU activation function on MNIST data set

library  Keras
symptom  the validation accuracy is only around 20 percent
kind     input scale
defect   raw pixels from 0 to 255 go into the network
fix      pixels scaled to the range from -1 to 1
data     same, 10,000 images of Fashion MNIST, without the early stop so every run has 20 epochs
"""
from realbugs.kit import *


def program(fixed, run):
    (x, y), (xv, yv) = images("fashion_mnist", 10000, 2000)
    x, xv = x.astype(np.float32), xv.astype(np.float32)
    if fixed:
        x, xv = x / 127.5 - 1, xv / 127.5 - 1
    model = Sequential()
    model.add(Input((28, 28)))
    model.add(layers.Flatten())
    model.add(layers.Dense(128, activation="relu"))
    model.add(layers.Dense(128, activation="relu"))
    model.add(layers.Dense(10, activation="softmax"))
    model.compile(loss="categorical_crossentropy", optimizer="adam")
    run.fit(model, x, one_hot(y, 10), epochs=20, probe=xv, score=lambda: accuracy(output(model, xv), yv))
