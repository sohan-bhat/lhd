"""Implementing feature column resulting in 0% accuracy

library  Keras
symptom  the loss is NaN and the accuracy is 0 in all ten epochs
kind     other
defect   the flights have missing values, and the time of a flight gets a loss for two classes
fix      every missing value gets the value of the row before, and the mean squared error is the loss
data     stand-in, 8,000 generated flights with raw columns, where 1 percent have no arrival
scale    100 planes and 300 flight numbers instead of some thousands
"""
from realbugs.kit import *


def clock(minutes):
    """The time of day as the number 1430 for half past two."""
    return minutes // 60 % 24 * 100 + minutes % 60


def flights(count):
    """Five number columns, the groups of a flight as one-hot columns, the flight number, and the minutes in the air."""
    rng = np.random.default_rng(0)
    place = rng.integers(0, 70, count)
    distance = rng.integers(100, 2700, 70)[place]
    air_time = np.rint(18 + distance / 8 + rng.normal(0, 8, count))
    dep_delay = np.rint(rng.exponential(18, count) - 8)
    arr_delay = np.rint(dep_delay + rng.normal(-4, 12, count))
    leave = rng.integers(300, 1400, count)
    arrive = (leave + air_time + 25).astype(int)
    x = np.stack([clock(leave), dep_delay, clock(arrive), arr_delay, distance], axis=1).astype(np.float32)
    groups = [(rng.integers(0, 11, count), 11), (rng.integers(0, 100, count), 100), (rng.integers(0, 2, count), 2), (place, 70)]
    number = rng.integers(0, 300, count)
    gone = 1 + rng.choice(count - 1, count // 100, replace=False)
    x[gone, 2], x[gone, 3], air_time[gone] = np.nan, np.nan, np.nan
    return x, np.concatenate([one_hot(*g) for g in groups], axis=1), number, air_time.astype(np.float32)


def pad(column):
    """dataframe.fillna(method='pad') for one column."""
    return column[np.maximum.accumulate(np.where(np.isnan(column), 0, np.arange(len(column))))]


def program(fixed, run):
    x, groups, number, y = flights(10000)
    known = ~np.isnan(y)
    if fixed:
        x, y = np.stack([pad(column) for column in x.T], axis=1), pad(y)
    x = np.concatenate([x, groups], axis=1)
    order = np.random.default_rng(1).permutation(len(x))
    train, held_out = order[:8000], order[8000:]
    held_out = held_out[known[held_out]]
    columns, flight = Input(shape=(188,)), Input(shape=(1,), dtype="int64")
    start = keras.initializers.TruncatedNormal(stddev=1 / math.sqrt(8))
    h = layers.Flatten()(layers.Embedding(300, 8, embeddings_initializer=start)(flight))
    h = layers.Concatenate()([columns, h])
    h = layers.Dense(128, activation="relu")(h)
    h = layers.Dense(128, activation="relu")(h)
    h = layers.Dropout(0.1)(h)
    model = Model([columns, flight], layers.Dense(1)(h))
    loss = keras.losses.MeanSquaredError() if fixed else keras.losses.BinaryCrossentropy(from_logits=True)
    model.compile(optimizer="adam", loss=loss)
    xv = (x[held_out], number[held_out, None])
    run.fit(model, [x[train], number[train, None]], y[train], epochs=10, batch_size=32, probe=xv,
            score=lambda: minus_error(output(model, xv), y[held_out]))
