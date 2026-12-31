"""Keras autoencoder simple example has a strange output

library  Keras
symptom  the outputs are 0.80, 0.89 and 0.91 for the inputs 1, 2 and 3
kind     last activation
defect   a sigmoid on the output, which stays between 0 and 1
fix      no activation on the output, and 1,000 epochs for 100
data     same, nine equal rows of 1, 2 and 3
"""
from realbugs.kit import *


def program(fixed, run):
    x = np.array([[1, 2, 3]] * 9, dtype=np.float32)
    inputs = Input((3,))
    encoded = layers.Dense(3, activation="relu")(inputs)
    decoded = layers.Dense(3, activation=None if fixed else "sigmoid")(encoded)
    model = Model(inputs, decoded)
    model.compile(optimizer=keras.optimizers.Adadelta(learning_rate=1.0, epsilon=1e-8), loss="mse")
    run.watch(model, x, lambda: minus_error(output(model, x), x))
    for epoch in run.epochs(10):
        model.fit(x, x, epochs=100 if fixed else 10, batch_size=4, verbose=0, callbacks=[run.batches()])
