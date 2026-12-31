"""Keras NN loss not decreasing

library  Keras
symptom  the loss stays at 4.5549672 while the learning rate falls to 0.000001
kind     last activation
defect   a softmax on a single output is always 1
fix      a sigmoid output
data     same, 150 videos of ones and 150 videos of minus ones, where the first 210 are for training
scale    16 frames of 16x16 instead of 30 frames of 60x80, and all filters and units divided by 16
"""
from realbugs.kit import *


def program(fixed, run):
    x = np.ones((210, 16, 16, 16, 3), np.float32)
    x[150:] = -1
    y = np.repeat([1, 0], [150, 60])
    xv, yv = np.concatenate([x[:50], x[-50:]]), np.repeat([1, 0], 50)
    model = Sequential([Input(shape=(16, 16, 16, 3))])
    first = {"kernel_initializer": "glorot_normal", "bias_initializer": "glorot_normal"}
    for i, (filters, pool, stride) in enumerate([(4, (2, 2, 1), 2), (8, 2, 2), (16, 2, 2), (16, 2, 2), (16, 1, 1)]):
        model.add(layers.Conv3D(filters, 3, activation="relu", padding="same", **({} if i else first)))
        model.add(layers.LeakyReLU(negative_slope=0.3))
        model.add(layers.MaxPooling3D(pool_size=pool, strides=stride))
    model.add(layers.Flatten())
    model.add(layers.Dense(128))
    model.add(layers.Dropout(0.5))
    model.add(layers.Dense(128))
    model.add(layers.Dropout(0.5))
    model.add(layers.Dense(1, activation="sigmoid" if fixed else "softmax"))
    model.compile(loss="binary_crossentropy", optimizer=keras.optimizers.Nadam(learning_rate=0.02, epsilon=1e-08))
    slower = keras.callbacks.ReduceLROnPlateau(monitor="loss", factor=0.5, patience=3, min_lr=0.000001)
    run.fit(model, x, y, epochs=15, batch_size=15, callbacks=[slower], probe=xv,
            score=lambda: binary_accuracy(output(model, xv), yv))
