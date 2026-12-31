"""How to fix no validation accuracy?

library  Keras
symptom  training accuracy is 0.93 and validation accuracy is 0 from the first epoch
kind     last activation
defect   a softmax on a single output, trained by Adam with a learning rate of 0.00001
fix      a sigmoid output and RMSprop with a learning rate of 0.0001
data     stand-in, gray images of two Fashion-MNIST classes with raw pixels
scale    images of 28x28 in place of 560x560, and all filters and units divided by 10
"""
from realbugs.kit import *


def two_classes(x, y):
    return x[y < 2].astype("float32"), y[y < 2].reshape(-1, 1, 1)


def program(fixed, run):
    (x, y), (xv, yv) = images("fashion_mnist", 10000, 2000)
    (x, y), (xv, yv) = two_classes(x, y), two_classes(xv, yv)
    model = Sequential([
        Input((28, 28)),
        layers.Conv1D(32, 8, activation="relu"),
        layers.Dense(150, activation="relu"),
        layers.Dropout(0.6),
        layers.Dense(75, activation="relu"),
        layers.Dropout(0.6),
        layers.GlobalMaxPooling1D(keepdims=True),
        layers.Dense(1, activation="sigmoid" if fixed else "softmax"),
    ])
    if fixed:
        optimizer = keras.optimizers.RMSprop(learning_rate=0.0001)
    else:
        optimizer = keras.optimizers.Adam(learning_rate=0.00001)
    model.compile(optimizer=optimizer, loss="binary_crossentropy")
    run.watch(model, xv, lambda: binary_accuracy(output(model, xv), yv))
    for epoch in run.epochs(15):
        model.fit(x, y, epochs=4, batch_size=150, verbose=0, callbacks=[run.batches()])
