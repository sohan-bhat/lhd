"""Extremely low loss stays the same using Keras for CRNN

library  Keras 2.1.6
symptom  the loss is 4.6 in the first step and 0.00000012 in all later steps, with an accuracy of about 0.5
kind     dropout or normalization
defect   a dropout layer after the final softmax sets outputs of the network to zero
fix      no dropout layer after the softmax
data     stand-in, 640 generated spectrograms with 19 channels in four classes, and 360 steps instead of 1,000
scale    spectrograms of 32x32 instead of 128x128, and all filters and units before the last layer divided by 8
"""
from realbugs.kit import *


def spectrograms(rng, count):
    """Noise in 19 channels, where each class is louder in other rows."""
    label = rng.integers(0, 4, count)
    x = rng.normal(0, 0.5, (count, 19, 32, 32))
    for picture, c in zip(x, label):
        picture[:, 4 + 6 * c:10 + 6 * c] += rng.uniform(0.5, 1.5, (19, 1, 32))
    return x.astype(np.float32), one_hot(label, 4)


def program(fixed, run):
    rng = np.random.default_rng(0)
    (x, y), (xv, yv) = spectrograms(rng, 640), spectrograms(rng, 200)
    n_units = 256 // 8
    model = Sequential([  # only the first layer names channels_first, as in the post
        Input((19, 32, 32)),
        layers.Conv2D(n_units, 3, strides=3, padding="same", data_format="channels_first"),
        layers.Activation("relu"),
        layers.BatchNormalization(),
        layers.MaxPooling2D(pool_size=(2, 2), strides=(2, 2)),
        layers.Conv2D(n_units, 3, strides=3, padding="same"),
        layers.Activation("relu"),
        layers.BatchNormalization(),
        layers.MaxPooling2D(pool_size=(2, 2), strides=(2, 2)),
        layers.Dropout(0.3),
        layers.Reshape((n_units, -1)),
        layers.LSTM(n_units, return_sequences=True, go_backwards=True),
        layers.BatchNormalization(),
        layers.Activation("tanh"),
        layers.Dropout(0.3),
        layers.Flatten(),
        layers.Dense(100 // 8),
        layers.Activation("relu"),
        layers.Dense(4),
        layers.Activation("softmax"),
    ])
    if not fixed:
        model.add(layers.Dropout(0.3))
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=0.001), loss="categorical_crossentropy")
    run.watch(model, xv, lambda: accuracy(output(model, xv), yv))
    for epoch in run.epochs(15):
        for step in range(24):
            rows = np.random.choice(len(x), 64, replace=False)
            model.train_on_batch(x[rows], y[rows])
            run.batch()
