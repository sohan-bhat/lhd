"""Keras multi-class classifier probabilities are 0 and 1 valued

library  Keras
symptom  the network gives most images a probability of exactly 1 for two or all three classes
kind     last activation
defect   a sigmoid on the three outputs with categorical_crossentropy
fix      a softmax on the last layer
data     stand-in, about 3,000 images of three CIFAR-10 classes with raw pixels
scale    the unnamed convolution layers of the post are two more blocks with 32 and 64 filters
"""
from realbugs.kit import *


def three(x, y):
    kept = y.reshape(-1) < 3
    return x[kept].astype(np.float32), y.reshape(-1)[kept]


def program(fixed, run):
    train, test = images("cifar10", 10000, 2500)
    (x, y), (xv, yv) = three(*train), three(*test)
    model = Sequential([
        Input((32, 32, 3)),
        layers.Conv2D(16, kernel_size=(3, 3), activation="relu"),
        layers.MaxPooling2D(pool_size=(2, 2)),
        layers.BatchNormalization(),
        layers.Dropout(0.2),
        layers.Conv2D(32, kernel_size=(3, 3), activation="relu"),
        layers.MaxPooling2D(pool_size=(2, 2)),
        layers.BatchNormalization(),
        layers.Dropout(0.2),
        layers.Conv2D(64, kernel_size=(3, 3), activation="relu"),
        layers.MaxPooling2D(pool_size=(2, 2)),
        layers.BatchNormalization(),
        layers.Dropout(0.2),
        layers.Flatten(),
        layers.Dense(512, activation="relu"),
        layers.Dense(3, activation="softmax" if fixed else "sigmoid"),
    ])
    model.compile(loss="categorical_crossentropy", optimizer=keras.optimizers.Adam())
    run.fit(model, x, one_hot(y, 3), epochs=10, probe=xv, score=lambda: accuracy(output(model, xv), yv))
