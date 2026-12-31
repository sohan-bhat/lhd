"""Keras simple neural network for NOT logic generating wrong output

library  Keras
symptom  the loss stays at 0.5 for 100 epochs, and the prediction is 1 for both rows
kind     last activation
defect   a softmax on a single output
fix      a sigmoid on the single output
data     same, the two rows of the post
"""
from realbugs.kit import *


def program(fixed, run):
    X = np.array([[0.], [1.]], dtype=np.float32)
    y = np.array([[1.], [0.]], dtype=np.float32)
    inputs = Input(shape=(1,))
    x = layers.Dense(1024, activation="relu")(inputs)
    x = layers.Dense(2048, activation="relu")(x)
    predictions = layers.Dense(1, activation="sigmoid" if fixed else "softmax")(x)
    model = Model(inputs, predictions)
    model.compile(optimizer="adam", loss="mean_squared_error")
    run.watch(model, X, lambda: minus_error(output(model, X), y))
    for epoch in run.epochs(10):
        model.fit(X, y, epochs=10, verbose=0, callbacks=[run.batches()])
