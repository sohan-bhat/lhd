"""Implemention of Neural Networks

library  Keras
symptom  the accuracy is only 30 percent, while a random forest reaches 97 percent
kind     learning rate
defect   the default learning rate of 0.01 of SGD is too small for the number of training steps
fix      SGD with a learning rate of 0.1 and a Nesterov momentum of 0.9
data     same, the generator of the post with 10,000 training rows
"""
from realbugs.kit import *


def f(x):
    x = (1 / x) ** 3
    sin, cos = np.sin(2 * 3.14 * x) > 0, np.cos(2 * 3.14 * x) > 0
    return np.where(sin, np.where(cos, 0, 1), np.where(cos, 2, 3))


def program(fixed, run):
    rng = np.random.default_rng(0)
    train, test = rng.random((10000, 1)), rng.random((5000, 1))
    ytrain, ytest = one_hot(f(train), 4), one_hot(f(test), 4)
    model = Sequential()
    model.add(Input(shape=(1,)))
    for _ in range(3):
        model.add(layers.Dense(100))
        model.add(layers.Activation("sigmoid"))
    model.add(layers.Dense(4))
    model.add(layers.Activation("softmax"))
    optimizer = keras.optimizers.SGD(learning_rate=0.1, momentum=0.9, nesterov=True) if fixed else "sgd"
    model.compile(optimizer=optimizer, loss="categorical_crossentropy")
    run.fit(model, train, ytrain, epochs=10, batch_size=32, probe=test,
            score=lambda: accuracy(output(model, test), ytest))
