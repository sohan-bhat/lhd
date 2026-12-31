"""Keras Always Output a Constant Value

library  Keras
symptom  after training, the model always outputs a constant value
kind     input scale
defect   the input samples are not centered to a zero mean and not divided by the standard deviation
fix      the mean of all samples is subtracted, and the result is divided by the standard deviation
data     stand-in, 6,000 generated rows with 32 raw values near 500 and 65 classes
"""
from realbugs.kit import *


def program(fixed, run):
    (x, y), (xv, yv) = classes(8000, 32, 65, scale=5, shift=500)
    if fixed:
        mean, std = np.mean(x), np.std(x)
        x, xv = (x - mean) / std, (xv - mean) / std
    model = Sequential([
        Input(shape=(32,)),
        layers.Dense(32, activation="relu"),
        layers.Dense(20, activation="relu"),
        layers.Dense(65, activation="softmax"),
    ])
    model.compile(keras.optimizers.Adam(learning_rate=0.001), loss="binary_crossentropy")
    run.watch(model, xv, lambda: accuracy(output(model, xv), yv))
    for epoch in run.epochs(15):
        model.fit(x, one_hot(y, 65), batch_size=1000, epochs=20, shuffle=True, verbose=0, callbacks=[run.batches()])
