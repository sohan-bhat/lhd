"""Loss not decrasing and is very high keras

library  Keras
symptom  the loss stays at 646 and the accuracy at 0
kind     loss
defect   categorical_crossentropy gets class numbers instead of one-hot rows, and nothing is normalized
fix      sparse_categorical_crossentropy, and batch normalization before every dense layer
data     same, MNIST with raw pixels
"""
from realbugs.kit import *


def crossentropy(y, p):
    """The loss of TensorFlow 1, which multiplies the class number of a row with the logs of all ten outputs."""
    p = keras.ops.clip(p, 1e-7, 1 - 1e-7)
    return -keras.ops.sum(keras.ops.reshape(y, (-1, 1)) * keras.ops.log(p), axis=-1)


def program(fixed, run):
    (x, y), (xv, yv) = images("mnist", 2500, 1000)
    x, xv = x.astype(np.float32), xv.astype(np.float32)
    model = Sequential([Input(shape=(28, 28)), layers.Flatten()])
    for units, activation in ((784, "relu"), (128, "relu"), (10, "softmax")):
        if fixed:
            model.add(layers.BatchNormalization(axis=1, momentum=0.99))
        model.add(layers.Dense(units, activation=activation))
    model.compile(loss="sparse_categorical_crossentropy" if fixed else crossentropy, optimizer="adam")
    run.fit(model, x, y, epochs=10, batch_size=32, probe=xv, score=lambda: accuracy(output(model, xv), yv))
