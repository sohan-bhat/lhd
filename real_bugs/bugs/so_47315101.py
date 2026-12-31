"""Binary classification always outputs 1

library  Keras
symptom  the loss stays at 6.13 and the accuracy at 0.615, because every prediction is 1
kind     input scale
defect   raw columns of very different sizes go into the network
fix      columns scaled with StandardScaler
data     same, the breast cancer table with 426 training rows, for 10 epochs instead of 5
"""
from sklearn.preprocessing import StandardScaler

from realbugs.kit import *


def program(fixed, run):
    (x, y), (xv, yv) = table("breast_cancer")
    if fixed:
        scaler = StandardScaler().fit(x)
        x, xv = scaler.transform(x), scaler.transform(xv)
    model = Sequential([
        Input((30,)),
        layers.Dense(units=64, activation="relu"),
        layers.Dense(units=1, activation="sigmoid"),
    ])
    model.compile(loss="binary_crossentropy", optimizer="rmsprop")
    run.fit(model, x, y.reshape(426, -1), epochs=10, batch_size=32, probe=xv,
            score=lambda: binary_accuracy(output(model, xv), yv))
