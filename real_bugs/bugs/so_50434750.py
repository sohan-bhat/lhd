"""Python - RNN LSTM model low accuracy

library  Keras
symptom  the loss is 15.0343 and the accuracy 0.0570 in every epoch
kind     last activation
defect   a softmax on a single output is always 1
fix      a sigmoid on the last layer
data     stand-in, 10,000 generated rows with the six columns of the post and 5.7 percent of class 1
"""
from realbugs.kit import *


def signals(rng, count):
    y = (rng.random(count) < 0.057).astype(int)
    z = rng.normal(size=(count, 6)) + 1.5 * y[:, None] * np.array([1, -1, 1, 1, -1, 1])
    x = np.array([-0.25, 0.004, -0.015, -86.4, 0.87, -3.5]) + np.array([0.05, 0.005, 0.01, 5, 0.5, 2]) * z
    return x.reshape(-1, 1, 6).astype(np.float32), y


def program(fixed, run):
    rng = np.random.default_rng(0)
    (x_train, y_train), (x_test, y_test) = signals(rng, 10000), signals(rng, 2000)
    model = Sequential()
    model.add(Input(shape=(1, 6)))
    model.add(layers.LSTM(64, activation="relu"))
    model.add(layers.Dense(1, activation="sigmoid" if fixed else "softmax"))
    model.compile(loss="binary_crossentropy", optimizer="adam")
    run.fit(model, x_train, y_train, batch_size=128, epochs=10, probe=x_test,
            score=lambda: binary_accuracy(output(model, x_test), y_test))
