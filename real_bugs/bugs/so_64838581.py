"""Why I'm getting zero accuracy in Keras binary classification model?

library  Keras
symptom  accuracy remains zero even after 20 epochs
kind     loss
defect   the loss is told to expect logits, but the last layer has a sigmoid
fix      from_logits is set to False
data     stand-in, 90 training rows with 49 columns and labels of 0 and 1
"""
from realbugs.kit import *


def program(fixed, run):
    (x, y), (xv, yv) = classes(360, 49, spread=4, test=0.75)
    model = Sequential([
        Input((49,)),
        layers.Dense(256, activation="elu"),
        layers.Dense(128, activation="elu"),
        layers.Dense(64, activation="elu"),
        layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(optimizer="adam", loss=keras.losses.BinaryCrossentropy(from_logits=not fixed))
    run.watch(model, xv, lambda: binary_accuracy(output(model, xv), yv))
    for epoch in run.epochs(20):
        model.fit(x, y, epochs=5, batch_size=100, verbose=0, callbacks=[run.batches()])
