"""Keras Model not learning using Model API

library  Keras
symptom  the loss stays at 14.5482 and the accuracy at 0.0974 for 5 epochs
kind     start weights
defect   truncated normal start weights with a standard deviation of 0.05 and a LeakyReLU slope of 0.001
fix      the standard start weights, a slope of 0.01, and a learning rate of 0.0001 for 0.001
data     same, 2,000 rows of CIFAR-10 with raw pixels
scale    all filters and units divided by 16, with a deviation of 0.2 after layer 1 for the same signal
"""
from realbugs.kit import *


def program(fixed, run):
    (x, y), (xv, yv) = images("cifar10", 2000, 1000)
    slope = 0.01 if fixed else 0.001
    inputs = h = Input((32, 32, 3))
    for filters, deviation in ((4, 0.05), (8, 0.2), (16, 0.2), (32, 0.2)):
        start = "glorot_uniform" if fixed else keras.initializers.TruncatedNormal(mean=0.0, stddev=deviation)
        h = layers.ZeroPadding2D(2)(h)
        h = layers.Conv2D(filters, 5, strides=2, kernel_initializer=start)(h)
        h = layers.LeakyReLU(negative_slope=slope)(h)
    h = layers.Flatten()(h)
    for units in (128, 128):
        h = layers.Dense(units)(h)
        h = layers.LeakyReLU(negative_slope=slope)(h)
    h = layers.Dense(8)(h)
    model = Model(inputs, layers.Dense(10, activation="softmax")(h))
    rate = keras.optimizers.schedules.InverseTimeDecay(0.0001 if fixed else 0.001, decay_steps=1, decay_rate=1e-6)
    model.compile(loss="categorical_crossentropy", optimizer=keras.optimizers.Adam(learning_rate=rate))
    x, y = x.astype(np.float32), one_hot(y, 10)
    run.watch(model, xv, lambda: accuracy(output(model, xv), yv))
    for epoch in run.epochs(12):  # 768 steps, as many as in the post
        model.fit(x, y, epochs=2, batch_size=64, verbose=0, callbacks=[run.batches()])
