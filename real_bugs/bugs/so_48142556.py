"""One-hot vector prediction always returns the same value

library  Keras
symptom  every input gets the same three outputs, such as 0.470, 0.479 and 0.238
kind     other
defect   one line of the table holds inf, and a few values reach 32,832 while the mean is 0.21
fix      all lines with inf or with a huge value are removed
data     stand-in, 2,000 windows of 30 lines from a generated market with 25 columns of price and volume changes
scale    all filters and hidden units divided by 4
"""
from realbugs.kit import *


def market(count):
    """12 price changes in percent, 13 volumes compared with the days before, and the labels of the post."""
    rng = np.random.default_rng(0)
    days = np.arange(count + 25)
    price = 100 * np.cumprod(1.0006 + 0.0018 * np.sin(days * 2 * np.pi / 50) + rng.normal(0, 0.0024, count + 25))
    volume = np.rint(rng.lognormal(9.5, 0.5, count + 25))
    volume[[300, 1000, 1700]], volume[635] = 1, 0
    now = days[15:-10]
    columns = [100 * (price[now] / price[now - k] - 1) for k in range(1, 13)]
    with np.errstate(divide="ignore"):
        columns += [volume[now] / np.mean([volume[now - j] for j in range(1, k + 1)], axis=0) - 1 for k in range(1, 14)]
    future_5, future_10 = [price[now + k] / price[now] - 1 for k in (5, 10)]
    y = np.stack([future_5 >= 0.010, future_5 <= -0.010, (future_5 < 0.010) & (future_10 > -0.010)], axis=1)
    return np.stack(columns, axis=1).astype(np.float32), y.astype(np.float32)


def rolling_window(x, y, window=30):
    """Column after column of every window, with the label of the first line."""
    xs = np.stack([x[i:i + window].T.reshape(-1) for i in range(len(x) - window + 1)])
    return xs[:, :, None], y[:len(xs)]


def group(y):
    """0 for up, 1 for down, 2 for flat."""
    return np.where(y[:, 0] == 1, 0, np.where(y[:, 1] == 1, 1, 2))


def mean_accuracy(out, truth):
    """The mean accuracy of the three groups, because three of four lines are flat."""
    return np.mean([accuracy(out[truth == k], truth[truth == k]) for k in range(3)])


def relu(x):
    """The ReLU of TensorFlow at the time of the post, which gives 0 for nan."""
    return torch.where(x > 0, x, torch.zeros_like(x))


def program(fixed, run):
    x, y = market(2800)
    xv, yv = rolling_window(x[2029:], y[2029:])
    x, y = x[:2029], y[:2029]
    if fixed:
        clean = (np.abs(x) < 100).all(axis=1)
        x, y = x[clean], y[clean]
    xs, ys = rolling_window(x, y)
    order = np.random.permutation(len(xs))
    xs, ys = xs[order], ys[order]
    sample_weight = len(ys) / np.bincount(group(ys))[group(ys)]
    model = Sequential([
        Input(shape=(750, 1)),
        layers.Conv1D(32, 15, activation=relu),
        layers.MaxPooling1D(pool_size=3),
        layers.Dropout(0.4),
        layers.Conv1D(16, 15, activation=relu),
        layers.MaxPooling1D(pool_size=3),
        layers.Dropout(0.4),
        layers.Flatten(),
        layers.Dense(32, activation=relu),
        layers.Dropout(0.4),
        layers.Dense(3, activation="sigmoid"),
    ])
    model.compile(loss="mean_squared_error", optimizer=keras.optimizers.Nadam(learning_rate=0.002))
    run.fit(model, xs, ys, epochs=10, batch_size=16, sample_weight=sample_weight, validation_split=0.3,
            probe=xv, score=lambda: mean_accuracy(output(model, xv), group(yv)))
