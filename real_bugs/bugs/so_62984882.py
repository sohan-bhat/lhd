"""Problem with building an ANN for Iris Dataset

library  Keras, TensorFlow 2
symptom  the loss stays at 1.12
kind     loss
defect   a mean squared error between three softmax outputs and class numbers from 0 to 2
fix      categorical_crossentropy with one-hot labels, and inputs with a mean of 0 and a variance of 1
data     same, iris
"""
from realbugs.kit import *


def program(fixed, run):
    (x, y), (xv, yv) = table("iris", test=0.33)
    target = y.reshape(-1, 1).astype(np.float32)
    if fixed:
        mean, std = x.mean(0), x.std(0)
        x, xv, target = (x - mean) / std, (xv - mean) / std, one_hot(y, 3)
    model = Sequential([
        Input((4,)),
        layers.Dense(8, activation="relu"),
        layers.Dense(3, activation="softmax"),
    ])
    model.compile(optimizer=keras.optimizers.Adam(0.01), loss="categorical_crossentropy" if fixed else "mse")
    run.watch(model, xv, lambda: accuracy(output(model, xv), yv))
    for epoch in run.epochs(10):  # five epochs of the post in every recorded epoch
        model.fit(x, target, epochs=5, verbose=0, callbacks=[run.batches()])
