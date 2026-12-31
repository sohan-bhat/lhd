"""Keras LSTM for continuous input and continuous output

library  Keras
symptom  the accuracy is stuck at 37.5 percent, and the network keeps guessing 1
kind     last activation
defect   a softmax on a single output is always 1
fix      a sigmoid on the last layer
data     same, the eight steps of method 1 in the post, with 900 of the 3,000 epochs
"""
from realbugs.kit import *


def program(fixed, run):
    data = np.array([[[0], [0], [0], [1], [1], [0], [1], [1]]], np.float32)
    target = np.array([[[0], [0], [0], [1], [0], [1], [1], [0]]], np.float32)
    model = Sequential()
    model.add(Input(shape=(8, 1)))
    model.add(layers.GRU(10, return_sequences=True, reset_after=False))
    model.add(layers.GRU(10, return_sequences=True, reset_after=False))
    model.add(layers.Dense(1, activation="sigmoid" if fixed else "softmax"))
    model.compile(loss="binary_crossentropy", optimizer="adam")
    run.watch(model, data, lambda: binary_accuracy(output(model, data), target))
    for epoch in run.epochs(15):
        model.fit(data, target, epochs=60, verbose=0, callbacks=[run.batches()])
