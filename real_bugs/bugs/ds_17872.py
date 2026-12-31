"""Why does my neural net always converge on a trivial solution?

library  Keras
symptom  accuracy stays at exactly 0.2 for five classes and the loss at 12.8945
kind     input scale
defect   raw signals with large values and no scaling
fix      each signal is divided by the standard deviation of the signal
data     stand-in, five raw signals of 6,000 values with 1,000 noisy copies each
"""
from realbugs.kit import *


def signals(copies):
    rng = np.random.default_rng(0)
    speed, start = rng.uniform(1, 40, (5, 10, 1)), rng.uniform(0, 2 * np.pi, (5, 10, 1))
    waves = np.sin(2 * np.pi * speed * np.arange(6000) / 1000 + start).sum(axis=1)
    waves = 100 * waves / waves.std(axis=1, keepdims=True)
    y = np.arange(5 * copies) % 5
    return waves.astype(np.float32)[y] + 10 * rng.standard_normal((len(y), 6000), dtype=np.float32), y


def program(fixed, run):
    x, y = signals(1100)
    if fixed:
        x = x / x.std(axis=1, keepdims=True)
    x, y, xv, yv = x[:5000, :, None], y[:5000], x[5000:, :, None], y[5000:]
    model = Sequential([
        Input((6000, 1)),
        layers.Flatten(),
        layers.Dense(40, activation="relu"),
        layers.Dense(10, activation="relu"),
        layers.Dense(5, activation="relu"),
        layers.Activation("softmax"),
    ])
    model.compile(loss="categorical_crossentropy", optimizer=keras.optimizers.SGD(learning_rate=0.01))
    run.fit(model, x, one_hot(y, 5), epochs=10, batch_size=50, shuffle=True, probe=xv,
            score=lambda: accuracy(output(model, xv), yv))
