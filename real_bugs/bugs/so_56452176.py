"""Getting bad performance with a simple TensorFlow model

library  Keras, TensorFlow 1
symptom  the loss stays at 32.5705 and every prediction is 0 in some runs, also after 100 epochs
kind     hidden activation
defect   relu units die, also in the last layer, with a high learning rate and only 5 rows
fix      tanh, a linear last layer, a learning rate of 0.0005, clipped gradients, and random rows from 0 to 1
data     same, the 5 rows of the post for 200 epochs, or 10,000 of the 50,000 rows of the answer for 10 epochs
"""
from realbugs.kit import *


def program(fixed, run):
    if fixed:
        x_train = np.random.default_rng(0).random((10000, 1))
        opt = keras.optimizers.Adam(learning_rate=0.0005, clipvalue=0.5)
        size = 32
    else:
        x_train = np.tile([[.5], [1.0], [.4], [5], [25]], (20, 1))  # 20 epochs of 5 rows in each recorded epoch
        opt = keras.optimizers.Adam(learning_rate=0.01)
        size = 5
    y_train = x_train / 2
    model = Sequential([Input((1,))])
    model.add(layers.Dense(1, activation="tanh" if fixed else "relu"))
    model.add(layers.Dense(9, activation="tanh" if fixed else "relu"))
    model.add(layers.Dense(1, activation=None if fixed else "relu"))
    model.compile(loss="mean_squared_error", optimizer=opt)
    xv = np.linspace(0, 1, 101).reshape(-1, 1)
    run.fit(model, x_train, y_train, batch_size=size, shuffle=fixed, epochs=10,
            probe=xv, score=lambda: minus_error(output(model, xv), xv / 2))
