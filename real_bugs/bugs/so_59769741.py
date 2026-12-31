"""String pattern classifier with Tensorflow

library  TensorFlow.js, rebuilt in Keras
symptom  very poor results for every encoding of the strings
kind     hidden activation
defect   a softmax on both hidden layers and a mean squared error for four classes
fix      relu on the hidden layers, and categorical_crossentropy
data     stand-in, 1,500 sentence vectors of 512 numbers with a length of 1 and four classes
"""
from realbugs.kit import *


def program(fixed, run):
    (x, y), (xv, yv) = classes(2000, 512, 4, spread=4)
    x, xv = [a / np.linalg.norm(a, axis=1, keepdims=True) for a in (x, xv)]
    hidden = "relu" if fixed else "softmax"
    model = Sequential([
        Input((512,)),
        layers.Dense(4, activation=hidden, kernel_initializer="glorot_normal"),
        layers.Dense(4, activation=hidden, kernel_initializer="glorot_normal"),
        layers.Dense(4, activation="softmax", kernel_initializer="glorot_normal"),
    ])
    model.compile(loss="categorical_crossentropy" if fixed else "mean_squared_error",
                  optimizer=keras.optimizers.Adam(learning_rate=0.06))
    run.watch(model, xv, lambda: accuracy(output(model, xv), yv))
    for epoch in run.epochs(10):
        model.fit(x, one_hot(y, 4), epochs=5, batch_size=32, verbose=0, callbacks=[run.batches()])
