"""Keras: why the accuracy not changing when training

library  Keras
symptom  the accuracy stays at 0.7947 and the validation accuracy at 0.8260, also with 100 epochs
kind     input scale
defect   raw columns such as the balance and the salary of a customer go into the network
fix      all columns are scaled to the range from 0 to 1 with MinMaxScaler
data     stand-in, 9,500 generated customers of a bank with the 13 columns of the post, and 50 epochs
"""
from sklearn.preprocessing import MinMaxScaler

from realbugs.kit import *


def customers(count):
    """The columns of the post, from the credit score to the two for the gender, and a 1 for a customer who left."""
    rng = np.random.default_rng(0)
    left = (rng.random(count) < 0.2).astype(int)

    def pick(values, stay, leave):
        return np.where(left, rng.choice(values, count, p=leave), rng.choice(values, count, p=stay))

    score = np.rint(rng.normal(650, 97, count)).clip(350, 850)
    age = np.rint(rng.normal(36 + 22 * left, 8)).clip(18, 92)
    balance = pick([0, 1], [0.4, 0.6], [0.15, 0.85]) * rng.normal(120000, 30000, count).clip(3000)
    products = pick([1, 2, 3, 4], [0.5, 0.49, 0.01, 0], [0.35, 0.1, 0.4, 0.15])
    card, active = rng.random(count) < 0.7, pick([0, 1], [0.35, 0.65], [0.9, 0.1])
    country, gender = pick([0, 1, 2], [0.55, 0.15, 0.3], [0.2, 0.7, 0.1]), pick([0, 1], [0.4, 0.6], [0.7, 0.3])
    return np.column_stack([score, age, rng.integers(0, 11, count), balance, products, card, active,
                            rng.uniform(12, 200000, count), one_hot(country, 3), one_hot(gender, 2)]), left


def program(fixed, run):
    x, y = customers(12000)
    x, xv, y, yv = x[:9500], x[9500:], y[:9500], y[9500:]
    if fixed:
        scaler = MinMaxScaler(feature_range=(0, 1)).fit(x)
        x, xv = scaler.transform(x), scaler.transform(xv)
    model = Sequential([
        Input(shape=(13,)),
        layers.Dense(26, activation="relu"),
        layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(loss="binary_crossentropy", optimizer=keras.optimizers.SGD(learning_rate=0.02))
    run.watch(model, xv, lambda: binary_accuracy(output(model, xv), yv))
    for epoch in run.epochs(10):
        model.fit(x, y, epochs=5, batch_size=200, verbose=0, callbacks=[run.batches()])
