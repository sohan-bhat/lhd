"""Keras Masking for RNN with Varying Time Steps

library  Keras
symptom  every sample of the test set gets exactly the same prediction
kind     dropout or normalization
defect   the network has no normalization for the raw input
fix      a normalization layer after the masking layer
data     stand-in, 300 engine histories of up to 15 cycles with 24 raw sensor columns
"""
from keras import ops

from realbugs.kit import *


def engines():
    """Histories of 1 to 15 cycles with zeros in front, and the remaining life with a 1 for a seen failure."""
    rng = np.random.default_rng(0)
    means = np.array([0.5, 0.5, 100, 518.7, 642.7, 1590.5, 1408.9, 14.6, 21.6, 553.4, 2388.1, 9065.2,
                      1.3, 47.5, 521.4, 2388.1, 8143.8, 8.4, 0.03, 393.2, 2388, 100, 38.8, 23.3])
    life = rng.integers(1, 200, 450)
    wear = np.exp(-(life[:, None] + np.arange(14, -1, -1)) / 60)
    noise = rng.normal(size=(450, 15, 24))
    x = means * (1 + 0.002 * (3 * wear[..., None] * rng.normal(size=24) + noise))
    x[np.arange(15) < 15 - rng.integers(1, 16, size=(450, 1))] = 0
    return split(x, np.stack([life, np.ones(450)], 1), 1 / 3)


def activate(ab):
    return ops.stack([ops.exp(ab[:, 0]), ops.softplus(ab[:, 1])], axis=1)


def weibull_loglik_discrete(y_true, ab_pred):
    y, u, a, b = y_true[:, 0], y_true[:, 1], ab_pred[:, 0], ab_pred[:, 1]
    hazard0 = ops.power((y + 1e-35) / a, b)
    hazard1 = ops.power((y + 1) / a, b)
    return -ops.mean(u * ops.log(ops.exp(hazard1 - hazard0) - 1) - hazard1)


def program(fixed, run):
    (x, y), (xv, yv) = engines()
    if fixed:  # the same values as from a normalization layer after the masking layer
        mean, std = x[x.any(-1)].mean(0), x[x.any(-1)].std(0)
        x, xv = [np.where(a.any(-1, keepdims=True), (a - mean) / std, 0) for a in (x, xv)]
    model = Sequential([
        Input((15, 24)),
        layers.Masking(0.0),
        layers.LSTM(100),
        layers.Dense(2),
        layers.Activation(activate),
    ])
    model.compile(loss=weibull_loglik_discrete, optimizer=keras.optimizers.RMSprop(learning_rate=0.01))

    def score():
        value = -float(weibull_loglik_discrete(torch.tensor(yv), torch.tensor(output(model, xv))))
        return value if math.isfinite(value) else -1e30

    run.watch(model, xv, score)
    for epoch in run.epochs(20):
        model.fit(x, y, batch_size=1000, epochs=6, verbose=0, callbacks=[run.batches()])
