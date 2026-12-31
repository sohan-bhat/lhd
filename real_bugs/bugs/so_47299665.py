"""Keras: load image in generator vs load image outside of generator

library  Keras
symptom  a loss of 25.6 and an accuracy of 0.03 after one epoch, against 0.86 with another generator
kind     labels
defect   the array for the labels is never set back to zero, so the rows collect more and more classes
fix      new arrays of zeros for every batch
data     same, 5,000 images of MNIST with 285 steps, as in the 281 steps of the post
scale    all filters and units before the last layer divided by 4
"""
from realbugs.kit import *


def generator(images, labels, batch_size, fixed):
    batch_labels = np.zeros((batch_size, 10), np.float32)
    while True:
        if fixed:
            batch_labels = np.zeros((batch_size, 10), np.float32)
        index = np.random.choice(len(images), batch_size)
        batch_labels[np.arange(batch_size), labels[index]] = 1
        yield images[index].astype(np.float32) / 255, batch_labels  # every image is replaced in both versions


def program(fixed, run):
    (x, y), (xv, yv) = images("mnist", 5000, 1000)
    x, xv = x.reshape(-1, 28, 28, 1), xv.reshape(-1, 28, 28, 1).astype(np.float32) / 255
    model = Sequential([
        Input((28, 28, 1)),
        layers.Conv2D(8, kernel_size=(3, 3), activation="relu"),
        layers.Conv2D(16, (3, 3), activation="relu"),
        layers.MaxPooling2D(pool_size=(2, 2)),
        layers.Dropout(0.25),
        layers.Flatten(),
        layers.Dense(32, activation="relu"),
        layers.Dropout(0.5),
        layers.Dense(10, activation="softmax"),
    ])
    model.compile(loss="categorical_crossentropy", optimizer=keras.optimizers.Adadelta(learning_rate=1.0))
    batches = generator(x, y.reshape(-1), 128, fixed)
    run.watch(model, xv, lambda: accuracy(output(model, xv), yv))
    for epoch in run.epochs(15):
        for step in range(19):
            model.train_on_batch(*next(batches))
            run.batch()
