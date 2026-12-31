"""Classification or regression for prediction

library  Keras, TensorFlow 2
symptom  the network always predicts the same class, and the accuracy stays at about 20 percent
kind     last activation
defect   a second softmax after the softmax of the last layer
fix      the second softmax is removed
data     stand-in, 5,000 generated numbers from 0 to 10 in 15 classes, and the default rate of 0.01 for sgd
"""
from realbugs.kit import *


def program(fixed, run):
    x = np.random.default_rng(0).uniform(0, 10, (6250, 1))
    shares = np.array([0.8 / 14] * 6 + [0.2] + [0.8 / 14] * 8)  # the largest class has 20 percent of the rows
    y = np.searchsorted(10 * np.cumsum(shares)[:-1], x[:, 0])
    (x, y), (xv, yv) = split(x, y, 0.2)
    model = Sequential([
        Input((1,)),
        layers.Flatten(),
        layers.Dense(8, activation="relu"),
        layers.Dense(15, activation="softmax"),
    ])
    if not fixed:
        model.add(layers.Activation("softmax"))
    model.compile(loss="sparse_categorical_crossentropy", optimizer=keras.optimizers.SGD(learning_rate=0.01))
    run.watch(model, xv, lambda: accuracy(output(model, xv), yv))
    for epoch in run.epochs(10):
        model.fit(x, y, epochs=10, batch_size=128, verbose=0, callbacks=[run.batches()])
