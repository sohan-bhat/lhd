"""Implementation of AlexNet in Keras on cifar-10 gives poor accuracy

library  Keras
symptom  accuracy reaches only about 0.20
kind     hidden activation
defect   the two hidden dense layers have no activation
fix      a relu in both hidden dense layers
data     same, CIFAR-10 with 2,000 training rows and raw pixels as in the post
scale    images enlarged to 67x67 for 227x227, and all filters and units before the last layer divided by 8
"""
from realbugs.kit import *


def program(fixed, run):
    (x, y), (xv, yv) = images("cifar10", 2000, 1000)
    near = np.arange(67) * 32 // 67  # the nearest pixel, as in flow_from_directory
    x, xv = [a[:, near][:, :, near].astype("float32") for a in (x, xv)]
    model = Sequential([
        Input((67, 67, 3)),
        layers.Conv2D(filters=12, kernel_size=11, strides=4, activation="relu"),
        layers.MaxPooling2D(pool_size=3, strides=2),
        layers.Conv2D(filters=32, kernel_size=5, padding="same", activation="relu"),
        layers.MaxPooling2D(pool_size=3, strides=2),
        layers.Conv2D(filters=48, kernel_size=3, padding="same", activation="relu"),
        layers.Conv2D(filters=48, kernel_size=3, padding="same", activation="relu"),
        layers.Conv2D(filters=32, kernel_size=3, padding="same", activation="relu"),
        layers.MaxPooling2D(pool_size=3, strides=2),
        layers.Flatten(),
        layers.Dense(512, activation="relu" if fixed else None),
        layers.Dense(512, activation="relu" if fixed else None),
        layers.Dense(10, activation="softmax"),
    ])
    model.compile(optimizer="adam", loss="categorical_crossentropy")
    run.fit(model, x, one_hot(y, 10), epochs=15, batch_size=32, probe=xv, score=lambda: accuracy(output(model, xv), yv))
