"""Simple keras neural network stuck at 87.5% accuracy

library  Keras
symptom  the accuracy stays at 87.5 percent, because the answer is 1 for all eight rows
kind     last activation
defect   a softmax on a single output with categorical_crossentropy for two classes
fix      a sigmoid output with binary_crossentropy
data     same, the eight rows of the post, with 3,000 steps instead of 10, because 10 steps teach very little
"""
from realbugs.kit import *


def program(fixed, run):
    train_images = np.array([[0, 0, 0], [0, 0, 1], [0, 1, 0], [0, 1, 1], [1, 0, 0], [1, 0, 1], [1, 1, 0], [1, 1, 1]],
                            dtype=np.float32)
    train_labels = np.array([[0], [1], [1], [1], [1], [1], [1], [1]], dtype=np.float32)
    model = Sequential([
        Input((3,)),
        layers.Dense(6, activation="relu"),
        layers.Dense(6, activation="relu"),
        layers.Dense(1, activation="sigmoid" if fixed else "softmax"),
    ])
    model.compile(optimizer="adam", loss="binary_crossentropy" if fixed else "categorical_crossentropy")
    rows = np.tile(np.arange(8), 100)  # 100 passes in every recorded epoch
    run.fit(model, train_images[rows], train_labels[rows], epochs=15, batch_size=4, probe=train_images,
            score=lambda: binary_accuracy(output(model, train_images), train_labels))
