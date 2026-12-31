"""why the accuracy of my CNN decreasing after some epochs?

library  Keras
symptom  the accuracy reaches 0.999, then falls to 0.10 in epoch 11 and stays there
kind     last activation
defect   a sigmoid on the last layer with categorical_crossentropy for ten classes
fix      a softmax on the last layer
data     stand-in, 2,000 images of MNIST cut to 20x20, with a random zoom from 0.8 to 1.2
"""
from realbugs.kit import *


def zoom(x):
    """A random zoom for the height and the width of every image."""
    steps = 9.5 + (np.arange(20) - 9.5) * np.random.uniform(0.8, 1.2, (2, len(x), 1))
    high, wide = np.clip(np.rint(steps), 0, 19).astype(int)
    return x[np.arange(len(x))[:, None, None], high[:, :, None], wide[:, None, :]]


def program(fixed, run):
    (x, y), (xv, yv) = images("mnist", 2000, 1000)
    x, xv = (part[:, 4:24, 4:24, None].astype(np.float32) / 255 for part in (x, xv))
    y = one_hot(y, 10)
    classifier = Sequential()
    classifier.add(Input(shape=(20, 20, 1)))
    classifier.add(layers.Conv2D(32, (3, 3), activation="relu"))
    classifier.add(layers.MaxPooling2D(pool_size=(2, 2)))
    classifier.add(layers.Conv2D(32, (3, 3), activation="relu"))
    classifier.add(layers.MaxPooling2D(pool_size=(2, 2)))
    classifier.add(layers.Flatten())
    classifier.add(layers.Dense(128, activation="sigmoid"))
    classifier.add(layers.Dense(10, activation="softmax" if fixed else "sigmoid"))
    classifier.compile(optimizer="adam", loss="categorical_crossentropy")
    run.watch(classifier, xv, lambda: accuracy(output(classifier, xv), yv))
    for epoch in run.epochs(10):
        for _ in range(4):
            for rows in np.random.permutation(len(x)).reshape(-1, 50):
                classifier.train_on_batch(zoom(x[rows]), y[rows])
                run.batch()
