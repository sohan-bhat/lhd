"""Unable to train simple autoencoder in Keras

library  Keras
symptom  the loss only falls from 0.95 to 0.80 in 5 epochs, and the outputs look completely wrong
kind     last activation
defect   a sigmoid on the last layer, although the data is not in the range from 0 to 1
fix      no activation on the last layer, and every column of the data normalized
data     stand-in, 8,000 generated segments of six motion measures, with 2,500 steps instead of 3,570
scale    segments of 32 frames instead of 128, and all units divided by 5
"""
from realbugs.kit import *


def motion(rng, count):
    """Three accelerations and three turn rates of a moving person, with values of about -3 to 3."""
    frame, measure = np.arange(32)[None, :, None], np.arange(6)
    speed, start = rng.uniform(0.1, 0.6, (count, 1, 1)), rng.uniform(0, 2 * np.pi, (count, 1, 1))
    size = rng.gamma(2, 0.5, (count, 1, 1))
    level = rng.normal(0, 0.7, (count, 1, 6)) * np.where(measure < 3, 1, 0.1)
    x = level + size * np.sin(speed * frame + start + measure * np.pi / 3) + rng.normal(0, 0.1, (count, 32, 6))
    return x.reshape(count, 192).astype(np.float32)


def program(fixed, run):
    rng = np.random.default_rng(0)
    x, xv = motion(rng, 8000), motion(rng, 1000)
    mean, std = (x.mean(axis=0), x.std(axis=0) + 1e-8) if fixed else (0, 1)
    x, probe = (x - mean) / std, (xv - mean) / std
    model = Sequential([
        Input(shape=(192,)),
        layers.Dense(200, activation="sigmoid", name="enc0"),
        layers.Dense(70, activation="sigmoid", name="enc1"),
        layers.Dense(200, activation="sigmoid", name="dec0"),
        layers.Dense(192, activation=None if fixed else "sigmoid", name="dec1"),
    ])
    model.compile(optimizer="rmsprop", loss="mean_squared_error")
    run.fit(model, x, x, epochs=10, batch_size=32, probe=probe,
            score=lambda: minus_error(output(model, probe) * std + mean, xv))
