"""Tensorflow model always predict the same wrong value

library  TensorFlow.js, rebuilt in Keras
symptom  the loss stays at 99.14 and the output is close to 1 instead of 100
kind     last activation
defect   sigmoid layers, so the output stays between 0 and 1 and never reaches 100
fix      linear activations in all layers and the Adam optimizer
data     same, one row of fourteen 100s with the target 100
"""
from realbugs.kit import *


def program(fixed, run):
    x, y = np.full((1, 14), 100.0), np.full((1, 1), 100.0)
    activation = "linear" if fixed else "sigmoid"
    model = Sequential([Input(shape=(14,))])
    for units in (13, 5, 5, 1):
        model.add(layers.Dense(units, activation=activation, kernel_initializer="glorot_normal"))
    model.compile(optimizer="adam" if fixed else keras.optimizers.SGD(learning_rate=0.01), loss="mean_absolute_error")
    # The post trains and tests on the same row.
    run.watch(model, x, lambda: minus_error(output(model, x), y))
    for epoch in run.epochs(15):
        model.fit(x, y, batch_size=30, epochs=14, verbose=0, callbacks=[run.batches()])
