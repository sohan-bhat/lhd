"""Poor accuracy of CNN model with Keras

library  Keras
symptom  the accuracy is 10 percent, also with more epochs
kind     loss
defect   binary_crossentropy for ten classes, and a learning rate of 0.1
fix      categorical_crossentropy and a learning rate of 0.001
data     same, CIFAR-10 with 1,000 training rows
"""
from realbugs.kit import *


def program(fixed, run):
    (x, y), (xv, yv) = images("cifar10", 1000, 500)
    x, xv = x / 255, xv / 255
    cnn = Sequential([
        Input(shape=(32, 32, 3)),
        layers.Conv2D(25, (3, 3)),
        layers.MaxPooling2D((2, 2)),
        layers.Activation("relu"),
        layers.Conv2D(50, (3, 3)),
        layers.MaxPooling2D((2, 2)),
        layers.Activation("relu"),
        layers.Conv2D(100, (3, 3)),
        layers.MaxPooling2D((2, 2)),
        layers.Activation("relu"),
        layers.Flatten(),
        layers.Dense(100),
        layers.Activation("relu"),
        layers.Dense(10),
        layers.Activation("softmax"),
    ])
    cnn.compile(optimizer=keras.optimizers.Adam(learning_rate=0.001 if fixed else 0.1),
                loss="categorical_crossentropy" if fixed else "binary_crossentropy")
    run.fit(cnn, x, one_hot(y, 10), epochs=10, batch_size=10, probe=xv, score=lambda: accuracy(output(cnn, xv), yv))
