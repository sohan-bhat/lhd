"""Why does my Keras CNN always guess one number? Why is my Loss so high?

library  Keras
symptom  the network always guesses the same number, and the loss is high
kind     loss
defect   mean squared error between the ten softmax outputs and the class number
fix      categorical_crossentropy, with one-hot labels
data     same, MNIST with 2,000 training rows, and 30 epochs instead of 80
"""
from realbugs.kit import *


def program(fixed, run):
    (x, y), (xv, yv) = images("mnist", 2000, 1000)
    x, xv = [a.reshape(-1, 28, 28, 1).astype(np.float32) / 255 - 0.5 for a in (x, xv)]
    y = one_hot(y, 10) if fixed else y.reshape(-1, 1).astype(np.float32)
    model = Sequential([
        Input((28, 28, 1)),
        layers.Conv2D(32, kernel_size=3, activation="relu"),
        layers.MaxPooling2D(pool_size=(3, 3)),
        layers.Flatten(),
        layers.Dense(9, activation="relu"),
        layers.Dense(10, activation="softmax"),
    ])
    # The post writes optimzer="adam" with a missing letter, so Keras takes the default optimizer rmsprop.
    model.compile(optimizer="rmsprop", loss="categorical_crossentropy" if fixed else "mse")
    run.watch(model, xv, lambda: accuracy(output(model, xv), yv))
    for epoch in run.epochs(15):
        model.fit(x, y, epochs=2, batch_size=32, verbose=0, callbacks=[run.batches()])
