"""Validation loss increase and constant training accuracy 1D cnn

library  Keras
symptom  the training accuracy stays the same for 10 epochs and the validation loss goes up
kind     loss
defect   binary_crossentropy for 35 classes with a softmax output
fix      categorical_crossentropy
data     stand-in, 35 generated classes of sounds with 99 frequency values
"""
from realbugs.kit import *


def program(fixed, run):
    (x, y), (xv, yv) = classes(8000, 99, 35, spread=4.0, scale=0.25, test=0.2)
    x, xv = x.reshape(-1, 99, 1), xv.reshape(-1, 99, 1)
    model = Sequential([
        Input((99, 1)),
        layers.Conv1D(32, 3, activation="relu"),
        layers.Conv1D(16, 1, activation="relu"),
        layers.Flatten(),
        layers.Dropout(0.2),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.2),
        layers.Dense(64, activation="relu"),
        layers.Dense(35, activation="softmax"),
    ])
    loss = "categorical_crossentropy" if fixed else "binary_crossentropy"
    model.compile(loss=loss, optimizer=keras.optimizers.SGD(learning_rate=0.01))
    run.watch(model, xv, lambda: accuracy(output(model, xv), yv))
    for epoch in run.epochs(10):
        model.fit(x, one_hot(y, 35), epochs=2, batch_size=50, verbose=0, callbacks=[run.batches()])
