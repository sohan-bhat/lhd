"""Keras model doesn't seem to work

library  Keras
symptom  from epoch 2 on the loss stays at 4.9550 and the validation accuracy at 0.4375
kind     input scale
defect   raw pixels from 0 to 255 go into the network
fix      images with a mean of 0 and a standard deviation of 1
data     stand-in, 283 images of three Fashion-MNIST classes, enlarged to 56x56, with the shares of the post
"""
from realbugs.kit import *


def choose(x, y, counts):
    """The first images of a T-shirt, a pair of trousers and an ankle boot."""
    rows = np.sort(np.concatenate([np.flatnonzero(y == name)[:count] for name, count in zip((0, 1, 9), counts)]))
    large = x[rows].repeat(2, axis=1).repeat(2, axis=2)
    return large[..., None].astype(np.float32), np.searchsorted((0, 1, 9), y[rows])


def program(fixed, run):
    (x, y), (xv, yv) = images("fashion_mnist", 4000, 4000)
    (x, y), (xv, yv) = choose(x, y, (196, 50, 37)), choose(xv, yv, (210, 150, 120))
    if fixed:
        mean, deviation = x.mean(), x.std()
        x, xv = (x - mean) / deviation, (xv - mean) / deviation
    model = Sequential()
    model.add(Input(shape=(56, 56, 1)))
    model.add(layers.Conv2D(32, (3, 3), kernel_initializer="random_uniform", activation="relu"))
    model.add(layers.MaxPool2D(pool_size=(2, 2)))
    model.add(layers.Conv2D(64, (3, 3), activation="relu"))
    model.add(layers.MaxPool2D(pool_size=(2, 2)))
    model.add(layers.Flatten())
    model.add(layers.Dense(128, activation="relu"))
    model.add(layers.Dense(3, activation="softmax"))
    rate = keras.optimizers.schedules.InverseTimeDecay(0.001, decay_steps=1, decay_rate=1e-4)
    sgd = keras.optimizers.SGD(learning_rate=rate, momentum=0.05, nesterov=True)
    model.compile(loss="categorical_crossentropy", optimizer=sgd)
    run.watch(model, xv, lambda: accuracy(output(model, xv), yv))
    for epoch in run.epochs(10):
        model.fit(x, one_hot(y, 3), epochs=4, verbose=0, callbacks=[run.batches()])
