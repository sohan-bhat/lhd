"""Keras overfits on one class Cifar-10

library  Keras
symptom  the training and the validation error do not go down, and all images get the third class
kind     learning rate
defect   a learning rate of 0.1 for SGD with a momentum of 0.9 is too large
fix      a learning rate of 0.01
data     same, 1,200 images of CIFAR-10
scale    all filters and units before the last layer divided by 2
"""
from realbugs.kit import *


def program(fixed, run):
    (x_train, y_train), (x_test, y_test) = images("cifar10", 1200, 500)
    x_train, x_test = x_train / 255, x_test / 255
    model = Sequential([
        Input(shape=(32, 32, 3)),
        layers.Conv2D(16, (3, 3), padding="same"),
        layers.Activation("relu"),
        layers.Conv2D(16, (3, 3)),
        layers.Activation("relu"),
        layers.MaxPooling2D(pool_size=(2, 2)),
        layers.Dropout(0.25),
        layers.Conv2D(32, (3, 3), padding="same"),
        layers.Activation("relu"),
        layers.Conv2D(32, (3, 3)),
        layers.Activation("relu"),
        layers.MaxPooling2D(pool_size=(2, 2)),
        layers.Dropout(0.25),
        layers.Flatten(),
        layers.Dense(256),
        layers.Activation("relu"),
        layers.Dropout(0.5),
        layers.Dense(10),
        layers.Activation("softmax"),
    ])
    rate = keras.optimizers.schedules.InverseTimeDecay(0.01 if fixed else 0.1, decay_steps=1, decay_rate=1e-6)
    sgd = keras.optimizers.SGD(learning_rate=rate, momentum=0.9, nesterov=True)
    model.compile(loss="categorical_crossentropy", optimizer=sgd)
    run.fit(model, x_train, one_hot(y_train, 10), batch_size=32, epochs=12, shuffle=True, probe=x_test,
            score=lambda: accuracy(output(model, x_test), y_test))
