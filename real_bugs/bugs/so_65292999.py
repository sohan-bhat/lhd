"""Why shuffling the data like this leads to a poor accuracy

library  Keras, TensorFlow 2
symptom  the accuracy is 0.13 after 5 epochs, against 0.91 with no shuffle
kind     labels
defect   only the images are shuffled, so the labels belong to other images
fix      the images and the labels are shuffled together
data     same, 10,000 images of Fashion MNIST for 10 epochs
"""
from sklearn.utils import shuffle

from realbugs.kit import *


def program(fixed, run):
    (x, y), (xv, yv) = images("fashion_mnist", 10000, 1000)
    if fixed:
        x, y = shuffle(x, y)
    else:
        x = shuffle(x)
    x, xv = x.reshape(-1, 784).astype(np.float32), xv.reshape(-1, 784).astype(np.float32)
    means, stds = x.mean(axis=0, keepdims=True), x.std(axis=0, keepdims=True)
    x, xv = (x - means) / (stds + 1e-7), (xv - means) / (stds + 1e-7)
    model = Sequential([
        Input((784,)),
        layers.Flatten(),
        layers.Dense(100, activation="relu"),
        layers.Dense(10, activation="softmax"),
    ])
    model.compile(loss="sparse_categorical_crossentropy", optimizer="nadam")
    run.fit(model, x, y, epochs=10, batch_size=32, probe=xv, score=lambda: accuracy(output(model, xv), yv))
