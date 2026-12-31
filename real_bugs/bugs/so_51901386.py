"""Loss not changing no matter the learning rate

library  Keras
symptom  the validation loss stays at 132.3744 from the first epoch, with every optimizer and learning rate
kind     last activation
defect   a relu on the last layer, and learning rates of 0.001 and more
fix      a softplus on the last layer and a learning rate of 0.0001
data     stand-in, 2,000 images of CIFAR-10 with the mean colors of three image parts as the nine targets
scale    32x32 images instead of 180x320, and all filters and units before the last layer divided by 8
"""
from realbugs.kit import *


def colors(x):
    """The mean red, green and blue of the top, the middle and the bottom of each image."""
    return np.concatenate([part.mean(axis=(1, 2)) for part in np.array_split(x, 3, axis=1)], axis=1)


def program(fixed, run):
    x, xv = (part[0].astype(np.float32) for part in images("cifar10", 2000, 500))
    model = Sequential([Input(shape=(32, 32, 3))])
    for block, filters in enumerate((8, 8, 16, 16)):
        if block > 0:
            model.add(layers.MaxPooling2D(pool_size=(2, 2), strides=2))
        model.add(layers.Conv2D(filters, 3, padding="same", activation="relu"))
        model.add(layers.Conv2D(filters, 3, padding="same", activation="relu"))
    model.add(layers.Flatten())
    model.add(layers.Dropout(0.5))
    model.add(layers.Dense(128, activation="relu"))
    model.add(layers.Dropout(0.5))
    model.add(layers.Dense(9, activation="softplus" if fixed else "relu"))
    adam = keras.optimizers.Adam(learning_rate=0.0001 if fixed else 0.001)
    model.compile(loss="mean_absolute_error", optimizer=adam)
    run.fit(model, x, colors(x), epochs=15, batch_size=32, probe=xv,
            score=lambda: minus_error(output(model, xv), colors(xv)))
