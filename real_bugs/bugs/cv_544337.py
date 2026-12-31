"""Same loss and accuracy on epochs

library  Keras, TensorFlow 2
symptom  the loss stays at 6.1132 and the accuracy at 0.3440 from the first epoch on
kind     last activation
defect   no activation on the last layer with categorical_crossentropy
fix      a softmax output
data     stand-in, 1,860 pictures from four classes of CIFAR-10
scale    pictures of 32x32 and not 150x150
"""
from realbugs.kit import *


def program(fixed, run):
    (x, y), (xv, yv) = images("cifar10", 6000, 2500)
    x, y = x[y[:, 0] < 4][:1860] / 255, one_hot(y[y < 4][:1860], 4)
    xv, yv = xv[yv[:, 0] < 4] / 255, yv[yv < 4]
    img_input = Input(shape=(32, 32, 3))
    h = layers.Conv2D(16, kernel_size=(3, 3), strides=(1, 1), padding="same", activation="relu")(img_input)
    h = layers.MaxPooling2D(pool_size=(2, 2))(h)
    h = layers.Conv2D(32, kernel_size=(3, 3), strides=(1, 1), padding="same", activation="relu")(h)
    h = layers.MaxPooling2D(pool_size=(2, 2))(h)
    h = layers.Dropout(0.2)(h)
    h = layers.Conv2D(64, kernel_size=(3, 3), strides=(1, 1), padding="same", activation="relu")(h)
    h = layers.MaxPooling2D(pool_size=(2, 2))(h)
    h = layers.Dropout(0.2)(h)
    h = layers.Flatten()(h)
    h = layers.Dense(512, activation="relu")(h)
    out = layers.Dense(4, activation="softmax" if fixed else None)(h)
    model = Model(img_input, out)
    model.compile(loss="categorical_crossentropy", optimizer="adam")
    run.fit(model, x, y, epochs=10, batch_size=20, probe=xv,  # 93 steps in each epoch as in the post
            score=lambda: accuracy(output(model, xv), yv))
