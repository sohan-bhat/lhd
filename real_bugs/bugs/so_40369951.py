"""The model from Keras give me same output

library  Keras
symptom  the network gives the same output for every input after 2,500 epochs
kind     learning rate
defect   a learning rate of 0.1 for Adam
fix      a learning rate of 0.001
data     stand-in, 1,000 prices between 180 and 240 with a smooth target between -1 and 1
"""
from realbugs.kit import *


def program(fixed, run):
    (x, y), (xv, yv) = numbers(1334, 1, scale=30, shift=210)
    model = Sequential([
        Input((1,)),
        layers.Dense(200),
        layers.Activation("sigmoid"),
        layers.Dense(75),
        layers.Activation("sigmoid"),
        layers.Dense(10),
        layers.Activation("sigmoid"),
        layers.Dense(1),
    ])
    model.compile(loss="mse", optimizer=keras.optimizers.Adam(learning_rate=0.001 if fixed else 0.1))
    run.watch(model, xv, lambda: minus_error(output(model, xv), yv))
    for epoch in run.epochs(15):
        model.fit(x, y, epochs=120, batch_size=500, verbose=0, callbacks=[run.batches()])
