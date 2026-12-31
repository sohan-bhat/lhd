"""Keras classifier accuracy steadily increases during training then drops to 0.25 (local minimum?)

library  Keras
symptom  the accuracy rises from 0.27 to 0.75 in 25 epochs, then falls to 0.25 and stays there
kind     last activation
defect   a sigmoid on the last layer with categorical_crossentropy for four classes
fix      a softmax on the last layer
data     stand-in, 4,000 generated rows with 283 columns in four balanced classes
"""
from realbugs.kit import *


def program(fixed, run):
    (x, y), (xv, yv) = classes(6000, 283, count=4, spread=12, scale=1 / 6, test=1 / 3)
    model = Sequential([Input(shape=(283,))])
    for units in (100, 150, 200, 200, 200):
        model.add(layers.Dense(units, kernel_initializer="random_normal", activation="relu"))
        model.add(layers.Dropout(0.2))
    model.add(layers.Dense(4, kernel_initializer="random_normal", activation="softmax" if fixed else "sigmoid"))
    rate = keras.optimizers.schedules.InverseTimeDecay(0.01, decay_steps=1, decay_rate=1e-6)
    sgd = keras.optimizers.SGD(learning_rate=rate, momentum=0.9, nesterov=True)
    model.compile(loss="categorical_crossentropy", optimizer=sgd)
    run.watch(model, xv, lambda: accuracy(output(model, xv), yv))
    for epoch in run.epochs(15):
        model.fit(x, one_hot(y, 4), epochs=2, verbose=0, callbacks=[run.batches()])
