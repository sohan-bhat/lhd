"""Why are some neural network structures unable to fit a problem?

library  Keras
symptom  the accuracy stays at 75 or 50 percent in half of the runs, also after 10,000 epochs
kind     learning rate
defect   a learning rate of 0.2 for Adam
fix      a learning rate of 0.01
data     same, the four rows of XOR, with 3,000 of the 10,000 steps
"""
from realbugs.kit import *


def program(fixed, run):
    x = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], np.float32)
    y = np.array([0, 1, 1, 0], np.float32)
    model = Sequential([
        Input(shape=(2,)),
        layers.Dense(4, activation="relu"),
        layers.Dense(16, activation="relu"),
        layers.Dense(1, activation="sigmoid"),
    ])
    optimizer = keras.optimizers.Adam(learning_rate=0.01 if fixed else 0.2)
    model.compile(optimizer=optimizer, loss="binary_crossentropy")
    # Every batch holds the four rows of XOR, and a recorded epoch has 200 epochs of the post.
    run.fit(model, np.tile(x, (200, 1)), np.tile(y, 200), epochs=15, batch_size=4, shuffle=False, probe=x,
            score=lambda: binary_accuracy(output(model, x), y))
