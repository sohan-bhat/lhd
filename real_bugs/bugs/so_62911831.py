"""Tensorflow model predicting Nans

library  Keras
symptom  the loss is nan in all 20 epochs, for every learning rate and batch size, and so are the predictions
kind     other
defect   missing ages in the input, and a softmax on the single output with a loss for logits
fix      rows with missing values removed, a sigmoid output, and the standard binary_crossentropy
data     stand-in, 801 generated passengers with the 16 columns of the post, and one age in five is missing
"""
from realbugs.kit import *


def passengers():
    """Age, two family counts, the log of the fare, and the one-hot columns for class, sex, harbour and cabin."""
    rng, count = np.random.default_rng(0), 1201
    man, level = rng.random(count) < 0.65, rng.choice(3, count, p=[0.24, 0.21, 0.55])
    age = rng.gamma(4.2, 7.1, count).clip(0.5, 80)
    fare = np.array([4.1, 2.8, 2.3])[level] + rng.normal(0, 0.6, count)
    harbour = rng.choice(3, count, p=[0.19, 0.09, 0.72])
    cabin = np.where(rng.random(count) < 0.77, 0, rng.integers(0, 8, count))
    x = np.column_stack([age, rng.poisson(0.5, count), rng.poisson(0.4, count), fare, one_hot(level, 3)[:, 1:],
                         man, one_hot(harbour, 3)[:, 1:], one_hot(cabin, 8)[:, 1:]]).astype(np.float32)
    value = -2.5 * man - level - 0.06 * age + rng.logistic(0, 0.5, count)
    y = (value > np.quantile(value, 0.62)).astype(np.float32)
    x[:801][rng.random(801) < 0.2, 0] = np.nan  # the held-out rows keep all ages
    return (x[:801], y[:801]), (x[801:], y[801:])


def program(fixed, run):
    (x, y), (xv, yv) = passengers()
    if fixed:
        full = ~np.isnan(x).any(axis=1)
        x, y = x[full], y[full]
    inputs = Input((16,))
    hidden = layers.Dense(10, activation="relu")(inputs)
    hidden = layers.Dense(5, activation="relu")(hidden)
    predictions = layers.Dense(1, activation="sigmoid" if fixed else "softmax")(hidden)
    model = Model(inputs, predictions)
    model.compile(
        loss="binary_crossentropy" if fixed else keras.losses.BinaryCrossentropy(from_logits=True),
        optimizer=keras.optimizers.Adam(learning_rate=0.0001),
    )
    run.fit(model, x, y[:, None], epochs=20, batch_size=5, shuffle=False,
            probe=xv, score=lambda: binary_accuracy(output(model, xv), yv))
