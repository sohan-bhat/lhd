"""Binary classification of 2d vectors with neural networks

library  Keras
symptom  accuracy stays at 0.0506 and the loss at 14.4782 for all 10 epochs
kind     last activation
defect   a softmax on a single output
fix      a sigmoid on the single output
data     same, the 40x40 grid with a rectangle of 10x10, where every third point is for the training
"""
from realbugs.kit import *


def grid(scale=40):
    """All points of the image, and a 1 for each point inside the rectangle."""
    points = (np.indices((scale, scale)) - scale / 2).reshape(2, -1).T.astype(np.float32)
    return points, (np.abs(points) < 5).all(axis=1).astype(int)


def program(fixed, run):
    points, labels = grid()
    train = np.arange(len(points)) % 3 == 0
    x, y, xv, yv = points[train], labels[train], points[~train], labels[~train]
    model = Sequential([
        Input((2,)),
        layers.Dense(20, activation="relu"),
        layers.Dense(1, activation="sigmoid" if fixed else "softmax"),
    ])
    model.compile(optimizer="adam", loss="binary_crossentropy")
    run.fit(model, x, y, epochs=10, probe=xv[::5], score=lambda: binary_accuracy(output(model, xv), yv))
