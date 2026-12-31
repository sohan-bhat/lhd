"""Model not learning with tf.keras.preprocessing.image_dataset_from_directory

library  Keras
symptom  the evaluation and the prediction always give the same class
kind     data order
defect   shuffle is False, so the split and the batches follow the order of the class folders
fix      shuffle is True
data     stand-in, birds, frogs and horses of CIFAR-10 enlarged to 64x64 with raw pixels
scale    images of 64x64 for 256x256, and all filters and hidden units divided by 4
"""
from realbugs.kit import *


def animals(x, y, rows):
    """The three classes in the order of the class folders."""
    x = np.concatenate([x[y[:, 0] == c][:rows] for c in (2, 6, 7)])
    return x.repeat(2, axis=1).repeat(2, axis=2).astype(np.float32), np.repeat(np.arange(3), rows)


def program(fixed, run):
    train, test = images("cifar10", 20000, 4000)
    x, y = animals(*train, 500)
    xv, yv = animals(*test, 200)
    if fixed:
        order = np.random.RandomState(123).permutation(len(x))
        x, y = x[order], y[order]
    x, y = x[:1200], one_hot(y, 3)[:1200]
    model = Sequential([
        Input((64, 64, 3)),
        layers.Conv2D(8, (3, 3), activation="relu"),
        layers.MaxPooling2D(pool_size=(2, 2)),
        layers.Conv2D(16, (3, 3), activation="relu"),
        layers.MaxPooling2D(pool_size=(2, 2)),
        layers.Conv2D(24, (3, 3), activation="relu"),
        layers.MaxPooling2D(pool_size=(2, 2)),
        layers.Conv2D(32, (3, 3), activation="relu"),
        layers.MaxPooling2D(pool_size=(2, 2)),
        layers.Flatten(),
        layers.Dense(128, activation="relu"),
        layers.Dense(3, activation="softmax"),
    ])
    model.compile(loss="categorical_crossentropy", optimizer=keras.optimizers.Adam(learning_rate=3e-4))
    run.fit(model, x, y, epochs=10, batch_size=16, shuffle=fixed, probe=xv,
            score=lambda: accuracy(output(model, xv), yv))
