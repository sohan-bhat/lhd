"""Loss is NAN using Keras on the MNIST digit set

library  Keras, TensorFlow 2
symptom  the loss is nan after one epoch, with a validation accuracy of 0.0958
kind     learning rate
defect   a callback raises the learning rate of SGD from 0.001 to 5.2 within one epoch
fix      the Adam optimizer with a learning rate of 0.001, and no callback
data     same, MNIST with 10,000 training rows, and the 1,719 steps of the post in 15 parts
"""
from realbugs.kit import *


class ExponentialLearningRate(keras.callbacks.Callback):
    def __init__(self, rate, factor):
        super().__init__()
        self.rate = rate
        self.factor = factor

    def on_train_batch_end(self, batch, logs=None):
        self.rate *= self.factor
        self.model.optimizer.learning_rate = self.rate


def program(fixed, run):
    (x, y), (xv, yv) = images("mnist", 10000, 1000)
    x, xv = x / 255, xv / 255
    model = Sequential([
        Input(shape=(28, 28)),
        layers.Flatten(),
        layers.Dense(300, activation="relu"),
        layers.Dense(100, activation="relu"),
        layers.Dense(10, activation="softmax"),
    ])
    optimizer = keras.optimizers.Adam(learning_rate=0.001) if fixed else keras.optimizers.SGD(learning_rate=0.001)
    model.compile(loss="sparse_categorical_crossentropy", optimizer=optimizer)
    callbacks = [] if fixed else [ExponentialLearningRate(rate=0.001, factor=1.005)]
    run.watch(model, xv, lambda: accuracy(output(model, xv), yv))
    for epoch in run.epochs(15):
        rows = np.random.choice(len(x), 115 * 32, replace=False)  # 115 steps, so 15 parts are the epoch of the post
        model.fit(x[rows], y[rows], batch_size=32, verbose=0, callbacks=[*callbacks, run.batches()])
