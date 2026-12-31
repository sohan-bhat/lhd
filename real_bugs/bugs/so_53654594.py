"""fit_generator trains with 0 accuracy

library  Keras
symptom  the loss stays near 15 and the accuracy near 0.03 for 36 classes
kind     input scale
defect   raw pixels from 0 to 255 go into the network
fix      pixels divided by 255
data     stand-in, 1,500 generated dark characters of 36 classes on white paper, for 10 epochs of 150 steps
"""
from realbugs.kit import *


def characters(count):
    """Each class is one pattern of dark squares, and each image has another place and another darkness."""
    rng = np.random.default_rng(0)
    patterns = rng.random((36, 5, 5)) < 0.5
    y = rng.integers(0, 36, count)
    x = np.full((count, 28, 28, 1), 250.0) + rng.normal(0, 5, (count, 28, 28, 1))
    for image, label in zip(x, y):
        row, col = rng.integers(2, 7, 2)
        image[row:row + 20, col:col + 20, 0] -= np.kron(patterns[label], np.ones((4, 4))) * rng.uniform(150, 230)
    return np.clip(x, 0, 255).astype(np.float32), y


def program(fixed, run):
    x, y = characters(2500)
    if fixed:
        x = x / 255
    x, xv, y, yv = x[:1500], x[1500:], one_hot(y[:1500], 36), y[1500:]
    model = Sequential([
        Input((28, 28, 1)),
        layers.Conv2D(20, kernel_size=(3, 3), activation="relu"),
        layers.Conv2D(20, kernel_size=(3, 3), activation="relu"),
        layers.Flatten(),
        layers.Dense(100, activation="relu"),
        layers.Dense(36, activation="softmax"),
    ])
    model.compile(loss="categorical_crossentropy", optimizer="adam")
    run.fit(model, x, y, epochs=10, batch_size=10, probe=xv, score=lambda: accuracy(output(model, xv), yv))
