"""LOSS not changeing in very simple KERAS binary classifier

library  Keras
symptom  the loss stays constant with every optimizer, learning rate and batch size
kind     last activation
defect   a softmax on a single output is always 1, and the first layer has a softmax too
fix      a sigmoid in both layers
data     same, the four rows of the post, with 100 passes in every recorded epoch
"""
from realbugs.kit import *


def program(fixed, run):
    data = np.array([[100, 35, 35, 12, 0], [101, 46, 35, 21, 0], [130, 56, 46, 3412, 1], [131, 58, 48, 3542, 1]])
    x = data[:, 1:-1]
    y_target = data[:, -1]
    x = x / np.linalg.norm(x)
    activation = "sigmoid" if fixed else "softmax"
    model = Sequential()
    model.add(Input(shape=(3,)))
    model.add(layers.Dense(3, activation=activation, kernel_initializer="lecun_normal", bias_initializer="lecun_normal"))
    model.add(layers.Dense(1, activation=activation, kernel_initializer="lecun_normal", bias_initializer="lecun_normal"))
    model.compile(optimizer=keras.optimizers.SGD(learning_rate=0.1), loss="binary_crossentropy")
    run.watch(model, x, lambda: binary_accuracy(output(model, x), y_target))
    for epoch in run.epochs(10):
        for _ in range(100):
            for rows in np.random.permutation(4).reshape(2, 2):
                model.train_on_batch(x[rows], y_target[rows])
                run.batch()
