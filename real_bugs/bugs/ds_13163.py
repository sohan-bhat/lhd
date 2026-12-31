"""MLP on Iris Data not working but it does fine on MNIST - Keras

library  Keras
symptom  the same three outputs of about 0.45 for every test row, like a random guess
kind     input scale
defect   preprocessing.normalize scales each row and not each column, and 10 epochs are too few
fix      preprocessing.scale, which centers and scales each column, and more epochs, here 750
data     same, the iris table with 100 rows for training and 50 rows for the score
"""
from realbugs.kit import *


def program(fixed, run):
    (x, y), (xv, yv) = table("iris", 1 / 3)
    if fixed:
        rows = np.concatenate([x, xv])
        x, xv = [(a - rows.mean(axis=0)) / rows.std(axis=0) for a in (x, xv)]
    else:
        x, xv = [a / np.linalg.norm(a, axis=1, keepdims=True) for a in (x, xv)]
    model = Sequential([
        Input((4,)),
        layers.Dense(8, kernel_initializer="random_uniform", activation="sigmoid"),
        layers.Dense(3, kernel_initializer="random_uniform", activation="sigmoid"),
    ])
    model.compile(optimizer="rmsprop", loss="binary_crossentropy")
    run.watch(model, xv, lambda: accuracy(output(model, xv), yv))
    for epoch in run.epochs(10):
        model.fit(x, one_hot(y, 3), epochs=75 if fixed else 1, verbose=0, callbacks=[run.batches()])
