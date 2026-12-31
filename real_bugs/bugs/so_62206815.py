"""Keras Neural network works but maybe something wrong with parameters

library  Keras
symptom  the network cannot learn to multiply the input by 2
kind     last activation
defect   a softmax on the output of a regression, and too few epochs
fix      no activation on the output, and more epochs
data     same, the two rows of the post, with 1,500 epochs instead of 5 in both versions
"""
from realbugs.kit import *


def program(fixed, run):
    xs = np.array([[1, 3, 4, 5], [9, 2, 3, 4]], np.float32).reshape(1, 2, 4)
    ys = np.array([[2, 6, 8, 10], [18, 4, 6, 8]], np.float32).reshape(1, 2, 4)
    model = Sequential()
    model.add(Input(shape=(2, 4)))
    model.add(layers.Dense(8))
    model.add(layers.Activation("relu"))
    model.add(layers.Dense(6))
    model.add(layers.Activation("relu"))
    model.add(layers.Dense(4))
    if not fixed:
        model.add(layers.Activation("softmax"))
    model.compile(optimizer=keras.optimizers.Adadelta(learning_rate=1.0), loss="mean_squared_error")
    run.watch(model, xs, lambda: minus_error(output(model, xs), ys))
    for epoch in run.epochs(15):
        model.fit(xs, ys, epochs=100, batch_size=1, verbose=0, callbacks=[run.batches()])
