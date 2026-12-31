"""Tensorflow model not improving

library  Keras, TensorFlow 2
symptom  the loss stays at 0.8833 and the accuracy at 0.43
kind     last activation
defect   a softmax on the single output, and a loss that expects values before the activation
fix      no activation on the last layer
data     stand-in, 100 minutes from 42 generated songs, where 43 percent are classical music
scale    songs of 4,450 samples, first kernel and stride divided by 100, and all filters and units by 10
"""
from realbugs.kit import *

LENGTH = 4450


def song(rng, classical):
    """Classical music is four slow tones, and other music is a drum of short noise with a bass tone."""
    t = np.arange(2 * LENGTH)
    if classical:
        tones = np.sin(2 * np.pi * t / rng.uniform(40, 200, (4, 1)) + rng.uniform(0, 6, (4, 1)))
        wave = (tones * rng.uniform(0.5, 1, (4, 1))).sum(axis=0) + rng.normal(0, 0.05, len(t))
    else:
        beat = np.exp(-(t % rng.integers(250, 400)) / 80)
        wave = beat * rng.normal(size=len(t)) + 0.3 * np.sin(2 * np.pi * t / rng.uniform(150, 300))
    return wave / np.abs(wave).max()


def minutes(rng, count):
    labels = np.repeat([1, 0], [18, 24])
    songs = [song(rng, label) for label in labels]
    x, y = np.zeros((count, LENGTH, 1), np.float32), np.zeros((count, 1), np.float32)
    for row in range(count):
        num, start = rng.integers(0, 42), rng.integers(0, LENGTH)
        x[row, :, 0], y[row] = songs[num][start:start + LENGTH], labels[num]
    return x, y


def program(fixed, run):
    rng = np.random.default_rng(0)
    (x, y), (xv, yv) = minutes(rng, 100), minutes(rng, 300)
    model = Sequential([
        Input((LENGTH, 1)),
        layers.Conv1D(filters=10, kernel_size=100, strides=50, activation="relu"),
        layers.Conv1D(filters=10, kernel_size=10, strides=3, activation="relu"),
        layers.LSTM(100),
        layers.Dense(50, activation="relu"),
        layers.Dense(25, activation="relu"),
        layers.Dense(1, activation=None if fixed else "softmax"),
    ])
    model.compile(optimizer="adam", loss=keras.losses.BinaryCrossentropy(from_logits=True))
    run.watch(model, xv, lambda: binary_accuracy(output(model, xv), yv, cut=0 if fixed else 0.5))
    for epoch in run.epochs(15):
        model.fit(x, y, epochs=10, verbose=0, callbacks=[run.batches()])
