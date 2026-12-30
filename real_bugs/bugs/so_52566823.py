"""Keras Sequential model loss won't decrease & remains constant through all epochs

library  Keras
symptom  the loss stays the same through all 100 epochs
kind     last activation
defect   a sigmoid on the output of a regression, where the targets are charges in dollars
fix      a linear output
data     stand-in, 1,331 generated insurance customers with age, body mass index and charges
"""
from realbugs.kit import *


def insurance():
    rng = np.random.default_rng(0)
    age = rng.integers(18, 65, 1331)
    bmi = rng.normal(30.7, 6.1, 1331).clip(16, 53)
    smoker = rng.random(1331) < 0.2
    charges = 1000 + 250 * (age - 18) + smoker * (9000 + 1200 * (bmi - 16)) + rng.exponential(2000, 1331)
    return np.column_stack([age, bmi, charges]), charges.reshape(-1, 1)


def program(fixed, run):
    (x, y), (xv, yv) = split(*insurance(), 0.3)
    model = Sequential([
        Input((3,)),
        layers.Dense(5, activation="sigmoid"),
        layers.Dense(4, activation="sigmoid"),
        layers.Dense(1, activation="linear" if fixed else "sigmoid"),
    ])
    model.compile(optimizer=keras.optimizers.SGD(learning_rate=0.1), loss="mse")
    run.watch(model, xv, lambda: minus_error(output(model, xv), yv))
    for epoch in run.epochs(20):
        model.fit(x, y, epochs=5, batch_size=32, shuffle=False, verbose=0, callbacks=[run.batches()])
