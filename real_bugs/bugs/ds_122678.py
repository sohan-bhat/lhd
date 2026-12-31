"""Very low Neural Network Accuracy for Titanic Survival Problem

library  Keras
symptom  the accuracy is very low
kind     last activation
defect   a softmax on a single output is always 1
fix      a sigmoid on the last layer
data     stand-in, 568 generated passengers with the eight columns of the Titanic table
"""
from sklearn.preprocessing import PowerTransformer

from realbugs.kit import *


def passengers(rng, count):
    place = rng.choice([1, 2, 3], count, p=[0.24, 0.21, 0.55])
    man = rng.random(count) < 0.65
    age = rng.normal(43 - 6 * place, 13).clip(1, 80).round()
    siblings, parents = rng.poisson(0.5, count), rng.poisson(0.4, count)
    fare = rng.lognormal(np.array([4.1, 2.9, 2.3])[place - 1], 0.5)
    port = rng.choice(3, count, p=[0.19, 0.09, 0.72])
    chance = 1 / (1 + np.exp(2.6 * man - 1.2 + 1.1 * (place - 2.3) + 0.035 * (age - 30) + 0.3 * siblings))
    x = np.stack([place, age, siblings, parents, fare, man, port == 1, port == 2], axis=1).astype(float)
    return x, (rng.random(count) < chance).astype(int)


def program(fixed, run):
    rng = np.random.default_rng(0)
    (x, y), (xv, yv) = passengers(rng, 568), passengers(rng, 1000)
    pt = PowerTransformer().fit(x)
    x, xv = pt.transform(x), pt.transform(xv)
    model = Sequential()
    model.add(Input(shape=(8,)))
    model.add(layers.Dense(256, activation="relu"))
    model.add(layers.Dense(32, activation="relu"))
    model.add(layers.Dense(4, activation="relu"))
    model.add(layers.Dense(1, activation="sigmoid" if fixed else "softmax"))
    model.compile(optimizer="SGD", loss="binary_crossentropy")
    run.watch(model, xv, lambda: binary_accuracy(output(model, xv), yv))
    for epoch in run.epochs(20):
        model.fit(x, y, epochs=5, verbose=0, callbacks=[run.batches()])
