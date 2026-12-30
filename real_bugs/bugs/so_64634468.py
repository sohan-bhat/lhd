"""Why the neural network is not learning?

library  Keras
symptom  the network learns nothing after 20 epochs with every optimizer and learning rate
kind     loss
defect   categorical_crossentropy with a single sigmoid output and labels of 0 and 1
fix      the mean squared error as the loss
data     same, make_classification of scikit-learn with 10,000 training rows
"""
from sklearn.datasets import make_classification

from realbugs.kit import *


def program(fixed, run):
    x, y = make_classification(n_samples=100000, n_features=2, n_redundant=0, n_informative=2, random_state=42)
    (x, y), (xv, yv) = split(x[:12500], y[:12500], 0.2)
    mean, deviation = x.mean(axis=0), x.std(axis=0)
    x, xv = (x - mean) / deviation, (xv - mean) / deviation
    inputs = Input((2,))
    h0 = layers.Dense(5, activation="relu")(inputs)
    h1 = layers.Dense(5, activation="relu")(h0)
    outputs = layers.Dense(1, activation="sigmoid")(h1)
    model = Model(inputs=inputs, outputs=outputs)
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=0.0001), loss="mse" if fixed else "categorical_crossentropy")
    run.fit(model, x, y, epochs=20, batch_size=128, probe=xv, score=lambda: binary_accuracy(output(model, xv), yv))
