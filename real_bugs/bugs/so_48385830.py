"""Simple Keras neural network isn't learning

library  Keras
symptom  the loss is nan and the accuracy 0.0987 in all 30 epochs
kind     hidden activation
defect   both layers have no activation
fix      a sigmoid in the first layer and a softmax in the last layer
data     same, 5,000 images of MNIST
"""
from realbugs.kit import *


def program(fixed, run):
    (x, y), (xv, yv) = images("mnist", 5000, 1000)
    x, xv = x.reshape(-1, 784) / 255, xv.reshape(-1, 784) / 255
    normal = keras.initializers.RandomNormal
    model = Sequential()
    model.add(Input(shape=(784,)))
    model.add(layers.Dense(30, activation="sigmoid" if fixed else None,
                           kernel_initializer=normal(stddev=1), bias_initializer=normal(stddev=1)))
    model.add(layers.Dense(10, activation="softmax" if fixed else None,
                           kernel_initializer=normal(stddev=1), bias_initializer=normal(stddev=1)))
    model.compile(optimizer=keras.optimizers.SGD(learning_rate=3.0), loss="mean_squared_error")
    run.fit(model, x, one_hot(y, 10), batch_size=10, epochs=10, probe=xv, score=lambda: accuracy(output(model, xv), yv))
