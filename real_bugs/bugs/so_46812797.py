"""Keras, stateless LSTM

library  Keras
symptom  the network does not converge and cannot answer first 1 and then 2
kind     data order
defect   the two steps are given as two sequences with one step each, so both have the same input
fix      one sequence with two steps, and return_sequences=True
data     same, the two steps of the post, which are also the only possible test
"""
from realbugs.kit import *


def program(fixed, run):
    n_unique, n_neurons, n_batch = 3, 20, 2
    if fixed:
        seqX = np.array([[[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]])
        seqY = np.array([[[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]])
    else:
        seqX = np.array([[[1.0, 0.0, 0.0]], [[1.0, 0.0, 0.0]]])
        seqY = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    model = Sequential([
        Input(shape=(2 if fixed else 1, n_unique)),
        layers.LSTM(n_neurons, return_sequences=fixed),
        layers.Dense(n_unique, activation="sigmoid"),
    ])
    model.compile(loss="binary_crossentropy", optimizer="adam")
    run.watch(model, seqX, lambda: accuracy(output(model, seqX).reshape(2, 3), [1, 2]))
    for epoch in run.epochs(15):
        model.fit(seqX, seqY, epochs=20, batch_size=n_batch, shuffle=False, verbose=0, callbacks=[run.batches()])
