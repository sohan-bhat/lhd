"""Exercise 4 by Andrew Ng in Keras.

library  Keras
symptom  the accuracy on the training images is 10 percent after 100 epochs
kind     last activation
defect   sigmoid in the hidden layer and in the output layer with categorical_crossentropy for ten digits
fix      relu in the hidden layer and softmax in the output layer
data     same, 5,000 digits of MNIST cut to the 20x20 pixels of the exercise
"""
from realbugs.kit import *


def program(fixed, run):
    (x, y), (xv, yv) = images("mnist", 5000, 1000)
    x, xv = [a[:, 4:24, 4:24].reshape(-1, 400).astype(np.float32) / 255 for a in (x, xv)]
    model = Sequential()
    model.add(Input((400,)))
    model.add(layers.Dense(25, use_bias=True, kernel_regularizer=keras.regularizers.L2(1),
                           activation="relu" if fixed else "sigmoid", kernel_initializer="glorot_uniform"))
    model.add(layers.Dense(10, use_bias=True, kernel_regularizer=keras.regularizers.L2(1),
                           activation="softmax" if fixed else "sigmoid", kernel_initializer="glorot_uniform"))
    model.compile(loss="categorical_crossentropy", optimizer="sgd")
    run.watch(model, xv, lambda: accuracy(output(model, xv), yv))
    for epoch in run.epochs(10):
        model.fit(x, one_hot(y, 10), batch_size=5000, epochs=10, verbose=0, callbacks=[run.batches()])
