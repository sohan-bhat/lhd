"""Neural Network Doesn't Learn Multiplication (Toy Example)

library  Keras
symptom  the loss stays at about 7.3e14 from epoch 3 on
kind     input scale
defect   raw inputs of up to 20,000 and raw products of up to 400,000,000
fix      inputs and targets with mean 0 and variance 1, and glorot_normal as the start weights
data     same, 2,500 pairs of random whole numbers up to 20,000 and the products, instead of 8,000 pairs
"""
from realbugs.kit import *


def program(fixed, run):
    pairs = np.random.default_rng(0).integers(0, 20000, (3500, 2)).astype(np.float64)
    x, xv = pairs[:2500], pairs[2500:]
    y, yv = x.prod(axis=1, keepdims=True), xv.prod(axis=1, keepdims=True)
    mean, std = 0.0, 1.0
    if fixed:
        x, xv = (x - x.mean(axis=0)) / x.std(axis=0), (xv - x.mean(axis=0)) / x.std(axis=0)
        mean, std = y.mean(), y.std()
        y = (y - mean) / std
    model = Sequential()
    model.add(Input(shape=(2,)))
    for _ in range(4):
        model.add(layers.Dense(20, kernel_initializer="glorot_normal" if fixed else "random_normal"))
        model.add(layers.LeakyReLU(negative_slope=0.001))
    model.add(layers.Dense(1))
    model.compile(loss="mean_squared_error", optimizer="adam")
    run.fit(model, x, y, epochs=20, batch_size=20, probe=xv,
            score=lambda: minus_error(output(model, xv) * std + mean, yv))
