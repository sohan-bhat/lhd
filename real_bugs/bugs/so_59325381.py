"""Low accuracy after training a CNN

library  Keras
symptom  the training accuracy is lower than 10 percent, with a large error
kind     labels
defect   the class numbers are divided by 255, so every label becomes 0
fix      class numbers that are not divided, and test images divided by 255
data     same, MNIST with 1,000 training rows
"""
from realbugs.kit import *


def program(fixed, run):
    (x_train, y_train), (x_test, y_test) = images("mnist", 1000, 500)
    x_train = x_train / 255
    x_test = x_test / 255  # also with the bug, because the score is about the training
    if not fixed:
        y_train = y_train / 255
    x_train, x_test = x_train.reshape(-1, 28, 28, 1), x_test.reshape(-1, 28, 28, 1)
    model = Sequential([
        Input(shape=(28, 28, 1)),
        layers.Conv2D(64, (3, 3), (1, 1), padding="same"),
        layers.MaxPooling2D(pool_size=(2, 2), padding="valid"),
        layers.Conv2D(32, (3, 3), (1, 1), padding="same"),
        layers.MaxPooling2D(pool_size=(2, 2), padding="valid"),
        layers.Flatten(),
        layers.Dense(128, activation="relu"),
        layers.Dense(10, activation="softmax"),
    ])
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy")
    run.fit(model, x_train, y_train.reshape(-1, 1), epochs=10, probe=x_test,
            score=lambda: accuracy(output(model, x_test), y_test))
