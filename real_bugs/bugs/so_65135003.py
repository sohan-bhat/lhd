"""How to train tensorflow.js on medical data

library  TensorFlow.js, rebuilt in Keras
symptom  the accuracy and the loss never change, and the result is the same for all data
kind     last activation
defect   a softmax on a single output is always 1, and the mean squared error is a loss for a regression
fix      a sigmoid on the last layer, binary_crossentropy, and the default learning rate of Adam
data     stand-in, 500 generated rows of ten whole numbers from 0 to about 400 with a 0 or 1 label
"""
from realbugs.kit import *


def program(fixed, run):
    (x, y), (xv, yv) = classes(625, 10, spread=1.5, scale=50, shift=150, test=0.2)
    x, xv = np.maximum(np.rint(x), 0), np.maximum(np.rint(xv), 0)
    model = Sequential([Input(shape=(10,))])
    for units in (10, 150, 250, 250, 250):
        model.add(layers.Dense(units, activation="relu", kernel_initializer="glorot_normal"))
    model.add(layers.Dense(1, activation="sigmoid" if fixed else "softmax", kernel_initializer="glorot_normal"))
    # The post does not give the learning rate, and no rate can change the weights when the output is always 1.
    model.compile(optimizer=keras.optimizers.Adam(), loss="binary_crossentropy" if fixed else "mean_squared_error")
    run.watch(model, xv, lambda: binary_accuracy(output(model, xv), yv))
    for epoch in run.epochs(20):
        model.fit(x, y[:, None], batch_size=32, epochs=3, verbose=0, callbacks=[run.batches()])
