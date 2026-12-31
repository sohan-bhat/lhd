"""Keep Getting Accuracy zero when training Neural Network - Python

library  Keras
symptom  the loss stays at 158.9353 and the accuracy at 0 in every epoch
kind     last activation
defect   a sigmoid output is at most 1, and the targets are interest rates of up to 28.8 percent
fix      the interest rates are scaled to the range from 0 to 1
data     stand-in, 990 generated loans with amount, income and years of work, and the rate in percent
"""
from realbugs.kit import *


def loans():
    """Three input columns scaled to the range from 0 to 1, as in the post, and the rate in percent."""
    rng = np.random.default_rng(0)
    amount = rng.integers(20, 801, 990) * 50.0
    income = rng.lognormal(11, 0.5, 990)
    years = rng.integers(1, 11, 990)
    rate = 9 + amount / 5000 - 3 * (np.log(income) - 11) + rng.normal(0, 2, 990)
    income[0] = 3328000  # one very high income, which gives the small scaled incomes of the post
    x = np.stack([amount, income, years], 1)
    return split((x - x.min(0)) / (x.max(0) - x.min(0)), rate.clip(5.3, 28.8), 0.3)


def program(fixed, run):
    (x, y), (xv, yv) = loans()
    low, high = (y.min(), y.max()) if fixed else (0, 1)
    model = Sequential([
        Input(shape=(3,)),
        layers.Dense(32, activation="relu"),
        layers.Dense(32, activation="relu"),
        layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(loss="mse", optimizer="adam")
    run.watch(model, xv, lambda: minus_error(output(model, xv) * (high - low) + low, yv))
    for epoch in run.epochs(20):
        model.fit(x, (y - low) / (high - low), batch_size=32, epochs=5, verbose=0, callbacks=[run.batches()])
