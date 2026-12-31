"""Neural network unable to predict

library  Keras
symptom  the network never reaches any accuracy or loss in 100 epochs
kind     other
defect   missing values in the data, which give nan in the scaled inputs and in the loss
fix      imputation, where a missing value gets the mean of that column in the five closest rows
data     stand-in, 2,000 generated rows with 22 columns, two classes, and 1 percent of missing values
"""
from sklearn.impute import KNNImputer
from sklearn.preprocessing import MinMaxScaler

from realbugs.kit import *


def program(fixed, run):
    (x, y), _ = classes(2000, 22, spread=1.5, scale=np.geomspace(0.1, 1000, 22), test=0)
    x[np.random.default_rng(1).random(x.shape) < 0.01] = np.nan
    if fixed:
        x = KNNImputer().fit_transform(x)
    (x, y), (xv, yv) = split(MinMaxScaler().fit_transform(x), y, 0.3)
    model = Sequential([
        Input((22,)),
        layers.Dense(20, activation="relu"),
        layers.Dense(20, activation="relu"),
        layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(optimizer="sgd", loss="binary_crossentropy")
    run.watch(model, xv, lambda: binary_accuracy(output(model, xv), yv))
    for epoch in run.epochs(10):
        model.fit(x, y, batch_size=32, epochs=10, verbose=0, callbacks=[run.batches()])
