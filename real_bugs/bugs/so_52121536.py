"""Keras custom activation function (not training)

library  Keras
symptom  the loss is instantly near zero, and the accuracy does not improve at all
kind     hidden activation
defect   the exponential in the custom activation is infinite for inputs above 88, so the gradient is NaN
fix      pixels divided by 255
data     same, MNIST, with raw pixels in the version with the bug
"""
from realbugs.kit import *


def custom_activation(x):
    return keras.ops.where(x > 0, x, keras.ops.exp(x) - 1)


def program(fixed, run):
    (x, y), (xv, yv) = images("mnist", 10000, 1000)
    x, xv = x.reshape(-1, 784).astype(np.float32), xv.reshape(-1, 784).astype(np.float32)
    if fixed:
        x, xv = x / 255, xv / 255
    model = Sequential([Input(shape=(784,))])
    for _ in range(8):
        model.add(layers.Dense(128))
        model.add(layers.Activation(custom_activation))
    model.add(layers.Dense(10))
    model.add(layers.Activation("sigmoid"))
    model.compile(optimizer=keras.optimizers.SGD(learning_rate=0.01), loss="categorical_crossentropy")
    run.fit(model, x, one_hot(y, 10), epochs=15, batch_size=64, probe=xv,
            score=lambda: accuracy(output(model, xv), yv))
