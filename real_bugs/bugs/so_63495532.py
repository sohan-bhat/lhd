"""Keras: simple neural network with simple data not working

library  Keras
symptom  the accuracy is still 0.667 and the loss 0.557 after 1,000 epochs
kind     input scale
defect   the feature from 0 to 30 is not normalized, and plain gradient descent has a small learning rate
fix      a normalized feature and Adam with a learning rate of 0.1
data     same, the 300 points of the post, and the points in between for the score
"""
from realbugs.kit import *


def program(fixed, run):
    X = np.concatenate([np.linspace(0, 10, 100), np.linspace(11, 20, 100), np.linspace(21, 30, 100)])[:, None]
    y = np.repeat([0.0, 1.0, 0.0], 100)
    xv = np.concatenate([np.linspace(0.05, 9.95, 99), np.linspace(11.05, 19.95, 99), np.linspace(21.05, 29.95, 99)])[:, None]
    yv = np.repeat([0.0, 1.0, 0.0], 99)
    if fixed:
        X, xv = [(a - X.mean()) / X.std() for a in (X, xv)]
    model = Sequential([
        Input(shape=(1,)),
        layers.Dense(2, activation="sigmoid"),
        layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(loss="binary_crossentropy", optimizer=keras.optimizers.Adam(learning_rate=0.1) if fixed else "sgd")
    run.watch(model, xv, lambda: binary_accuracy(output(model, xv), yv))
    for epoch in run.epochs(20):
        model.fit(X, y[:, None], epochs=10, batch_size=32, verbose=0, callbacks=[run.batches()])
