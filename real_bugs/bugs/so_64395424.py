"""Basic Tensorflow Model shows random outcomes

library  Keras
symptom  after 1,000 epochs the loss is 3.8562 and all outputs are 0 or below, and only some runs work
kind     last activation
defect   the last layer has no activation for the binary cross entropy
fix      a sigmoid on the last layer
data     same, the four rows of the post, where only 1 and 1 give a 1
"""
from realbugs.kit import *


def program(fixed, run):
    data = np.array([[1, 1], [1, 0], [0, 1], [0, 0]], dtype=np.float32)
    results = np.array([[1], [0], [0], [0]], dtype=np.float32)
    model = Sequential([
        Input((2,)),
        layers.Dense(2, activation="relu"),
        layers.Dense(128, activation="relu"),
        layers.Dense(1, activation="sigmoid" if fixed else None),
    ])
    model.compile(loss=keras.losses.BinaryCrossentropy(), optimizer="adam")
    run.watch(model, data, lambda: minus_error(output(model, data), results))
    for epoch in run.epochs(15):
        model.fit(data, results, epochs=67, verbose=0, callbacks=[run.batches()])
