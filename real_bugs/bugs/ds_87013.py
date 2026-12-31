"""Predicting Player Position from pervious positions and LSTMs

library  Keras
symptom  all predictions are basically a single point, the mean of the targets
kind     input scale
defect   the positions of the players are not normalized
fix      normalized positions
data     stand-in, 8 series of 20 steps with the positions of 13 players and the ball in meters
"""
from realbugs.kit import *


def game():
    """Eight parts of one attack on a field of 105x68 meters, and the position of the first player five steps later."""
    rng = np.random.default_rng(0)
    speed = rng.normal(size=(1, 14, 2)) * 0.25
    walk = np.cumsum(speed + np.cumsum(rng.normal(size=(60, 14, 2)) * 0.05, axis=0), axis=0)
    places = (rng.uniform([20, 15], [85, 53], (14, 2)) + walk).reshape(60, 28)
    starts = range(0, 40, 5)
    return np.stack([places[s:s + 20] for s in starts]), np.stack([places[s + 24, :2] for s in starts])


def program(fixed, run):
    inp, out = game()
    mean, std = np.zeros(2), np.ones(2)
    x = inp
    if fixed:
        mean, std = out.mean(0), out.std(0)
        x = (inp - inp.mean((0, 1))) / inp.std((0, 1))
    y = (out - mean) / std
    model = Sequential([Input((20, 28))])
    model.add(layers.LSTM(128, return_sequences=True))
    model.add(layers.LSTM(128, return_sequences=False))
    model.add(layers.Dense(64, activation="relu"))
    model.add(layers.Dense(2, activation="linear"))
    model.compile(loss="mae", optimizer="adam")
    # Each recorded epoch holds 10 of the 150 epochs of the post, and one batch holds all 8 series.
    run.fit(model, np.tile(x, (10, 1, 1)), np.tile(y, (10, 1)), batch_size=8, shuffle=False, epochs=15,
            probe=x, score=lambda: minus_error(output(model, x) * std + mean, out))
