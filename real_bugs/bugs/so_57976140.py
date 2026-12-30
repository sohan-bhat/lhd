"""Keras model learning to give wrong answers training accuracy raising to 0.8 to then deacrease dramatically down to 0.1

library  Keras
symptom  training accuracy rises to 0.82 and then falls to 0.12, and the validation loss rises to 1.29
kind     last activation
defect   the last layer has no activation for binary_crossentropy
fix      a sigmoid on the last layer
data     same, IMDB reviews
scale    1,500 reviews of 100 words for 20,000 reviews of 500 words
"""
from realbugs.kit import *


def program(fixed, run):
    (x, y), (xv, yv) = reviews(2000, 100, 1500, 1000)
    model = Sequential([
        Input((100,)),
        layers.Embedding(2000, 128),
        layers.Conv1D(32, 7, activation="relu"),
        layers.MaxPooling1D(5),
        layers.Conv1D(32, 7, activation="relu"),
        layers.GlobalMaxPooling1D(),
        layers.Dense(1, activation="sigmoid" if fixed else None),
    ])
    model.compile(optimizer="rmsprop", loss="binary_crossentropy")
    run.fit(model, x, y, epochs=20, batch_size=128, probe=xv, score=lambda: binary_accuracy(output(model, xv), yv))
