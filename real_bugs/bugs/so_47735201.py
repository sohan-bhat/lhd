"""Rewriting Sequential model using Functional API

library  Keras
symptom  the training accuracy stays at 0.10, while the Sequential model reaches 0.50 in three epochs
kind     last activation
defect   a relu in the last convolution before the average pooling and the softmax
fix      no activation in the last convolution
data     same, 2,000 images of CIFAR-10
scale    all filters before the last layer divided by 2
"""
from realbugs.kit import *


def program(fixed, run):
    (x_train, y_train), (x_test, y_test) = images("cifar10", 2000, 1000)
    x_train, x_test = x_train / 255, x_test / 255
    model_input = Input(shape=(32, 32, 3))
    x = layers.Conv2D(16, (5, 5), activation="relu", padding="valid")(model_input)
    x = layers.Conv2D(16, (1, 1), activation="relu")(x)
    x = layers.Conv2D(16, (1, 1), activation="relu")(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Dropout(0.5)(x)
    x = layers.Conv2D(32, (3, 3), activation="relu", padding="valid")(x)
    x = layers.Conv2D(32, (1, 1), activation="relu")(x)
    x = layers.Conv2D(32, (1, 1), activation="relu")(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Dropout(0.5)(x)
    x = layers.Conv2D(64, (3, 3), activation="relu", padding="valid")(x)
    x = layers.Conv2D(16, (1, 1), activation="relu")(x)
    x = layers.Conv2D(10, (1, 1), activation=None if fixed else "relu")(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Activation("softmax")(x)
    model = Model(model_input, x)
    model.compile(loss="categorical_crossentropy", optimizer="adam")
    run.fit(model, x_train, one_hot(y_train, 10), batch_size=32, epochs=15, probe=x_test,
            score=lambda: accuracy(output(model, x_test), y_test))
