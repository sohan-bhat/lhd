"""Keras simplest conv network not learning anything

library  Keras
symptom  accuracy is stuck on 10% at every epoch, where the same network in PyTorch gets 35%
kind     learning rate
defect   the default learning rate of 0.001 for Adam is too high for raw pixels
fix      a learning rate of 0.00001
data     same, CIFAR-10 with 2,000 training rows
"""
from realbugs.kit import *


def program(fixed, run):
    (x, y), (xv, yv) = images("cifar10", 2000, 1000)
    x, xv = x.astype("float32"), xv.astype("float32")
    model = Sequential([
        Input((32, 32, 3)),
        layers.Conv2D(16, 3, padding="same", activation="relu"),
        layers.Flatten(),
        layers.Dense(10, activation="softmax"),
    ])
    optimizer = keras.optimizers.Adam(learning_rate=0.00001 if fixed else 0.001)
    model.compile(optimizer=optimizer, loss="sparse_categorical_crossentropy")
    run.watch(model, xv, lambda: accuracy(output(model, xv), yv))
    for epoch in run.epochs(10):
        model.fit(x, y, epochs=4, batch_size=32, verbose=0, callbacks=[run.batches()])
