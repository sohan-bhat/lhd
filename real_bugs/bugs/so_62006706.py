"""Prediction by Neural network Keras is not working

library  Keras
symptom  the first row gives 0.56, 1.08 and 1.79 after the training, where 6, 11 and 14 are right
kind     data order
defect   1,000 epochs on the second row erase what 1,000 epochs on the first row taught the network
fix      both rows mixed in one training set
data     same, the two rows of the post
"""
from realbugs.kit import *


def program(fixed, run):
    x = np.array([[1, 2, 3, 4, 5, 6, 7, 8], [18, 17, 16, 15, 14, 13, 12, 11]], "float32").reshape(2, 8, 1)
    y = np.array([[6, 11, 14], [1, 2, 3]], "float32")
    model = Sequential([
        Input((8, 1)),
        layers.Conv1D(filters=64, kernel_size=3, activation="relu"),
        layers.Conv1D(filters=64, kernel_size=3, activation="relu"),
        layers.Dropout(0.5),
        layers.MaxPooling1D(pool_size=2),
        layers.Flatten(),
        layers.Dense(100, activation="relu"),
        layers.Dense(3),
    ])
    model.compile(loss="mean_squared_error", optimizer="adam")
    # The post has only these two rows, so the score uses the rows of the training.
    run.watch(model, x, lambda: minus_error(output(model, x), y))
    for epoch in run.epochs(20):
        rows = [0, 1] if fixed else [0] if epoch <= 10 else [1]
        model.fit(x[rows], y[rows], epochs=100, verbose=0, callbacks=[run.batches()])
