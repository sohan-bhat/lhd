"""Cannot train a neural network solving XOR mapping

library  Keras
symptom  the loss stays at 0.6667 from the first to the last epoch, and every prediction is 1
kind     last activation
defect   the output of a softmax on a single unit is always 1
fix      no activation on the last layer
data     same, the six rows of the post, which are also used for the score
"""
from realbugs.kit import *


def program(fixed, run):
    x = np.array([[1.0, 1], [0, 0], [1, 0], [0, 1], [1, 1], [0, 0]])
    y = np.array([[0.0], [0], [1], [1], [0], [0]])
    model = Sequential([
        Input((2,)),
        layers.Dense(2, kernel_initializer="random_uniform", activation="sigmoid"),
        layers.Dense(3, kernel_initializer="random_uniform", activation="sigmoid"),
        layers.Dense(1, kernel_initializer="random_uniform", activation=None if fixed else "softmax"),
    ])
    decay = keras.optimizers.schedules.InverseTimeDecay(0.001, decay_steps=1, decay_rate=1e-6)
    sgd = keras.optimizers.SGD(learning_rate=decay, momentum=0.9, nesterov=True)
    model.compile(loss="mean_squared_error", optimizer=sgd)
    run.watch(model, x, lambda: minus_error(output(model, x), y))
    for epoch in run.epochs(20):
        model.fit(x, y, epochs=50, verbose=0, callbacks=[run.batches()])
