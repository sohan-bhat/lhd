"""Linear Regression coefficients through ANN

library  Keras
symptom  the weights are 0.98 and 0.84 after 500 epochs, and linear regression finds 175 and 273
kind     optimizer
defect   the Adam optimizer, where plain gradient descent fits this convex problem
fix      the sgd optimizer
data     same, the 500 generated rows of the post
"""
from sklearn.datasets import make_regression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

from realbugs.kit import *


def program(fixed, run):
    X, y = make_regression(n_samples=500, n_features=2, n_targets=1, bias=10.0, noise=15, shuffle=True, random_state=4)
    X = MinMaxScaler().fit_transform(X)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.33, random_state=42)
    X_train, y_train = X_train[:268], y_train[:268]  # validation_split=0.2 takes the last rows away
    model = Sequential([
        Input(shape=(2,)),
        layers.Dense(1, kernel_initializer="normal", activation="linear"),
    ])
    model.compile(loss="mean_squared_error", optimizer="sgd" if fixed else "adam")
    run.watch(model, X_test, lambda: minus_error(output(model, X_test), y_test))
    for epoch in run.epochs(10):
        model.fit(X_train, y_train[:, None], epochs=50, batch_size=32, verbose=0, callbacks=[run.batches()])
