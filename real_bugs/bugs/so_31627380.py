"""Trying Kaggle Titanic with keras .. getting loss and valid_loss -0.0000

library  Keras
symptom  the loss and the validation loss are -0.0000 in all ten epochs
kind     last activation
defect   a softmax on a single output with categorical_crossentropy for two classes
fix      a sigmoid output with binary_crossentropy
data     stand-in, 712 generated passengers with the ten raw or numbered columns of the Titanic table
"""
from realbugs.kit import *


def passengers(rng, count):
    """Class, name, sex, age, siblings, parents, ticket, fare, cabin and port, where 186 is a missing cabin."""
    place, man = rng.choice(3, count, p=[0.24, 0.21, 0.55]), rng.random(count) < 0.65
    age = rng.normal(37 - 6 * place, 13).clip(1, 80).round()
    siblings, parents = rng.poisson(0.5, count), rng.poisson(0.4, count)
    fare = rng.lognormal(np.array([4.1, 2.9, 2.3])[place], 0.5)
    cabin = np.where((place == 0) & (rng.random(count) < 0.8), rng.integers(0, 186, count), 186)
    chance = 1 / (1 + np.exp(-1.2 + 2.6 * man + 1.1 * (place - 1.3) + 0.035 * (age - 30) + 0.3 * siblings))
    x = np.column_stack([place, rng.integers(0, 1307, count), man, age, siblings, parents,
                         rng.integers(0, 929, count), fare, cabin, rng.choice(3, count, p=[0.19, 0.09, 0.72])])
    return x.astype(np.float32), (rng.random(count) < chance).astype(np.float32)[:, None]


def program(fixed, run):
    rng = np.random.default_rng(0)
    (x, y), (xv, yv) = passengers(rng, 712), passengers(rng, 1000)
    model = Sequential()
    model.add(Input((10,)))
    model.add(layers.Dense(512))
    model.add(layers.Activation("relu"))
    model.add(layers.Dropout(0.5))
    model.add(layers.Dense(1))
    model.add(layers.Activation("sigmoid" if fixed else "softmax"))
    model.compile(loss="binary_crossentropy" if fixed else "categorical_crossentropy", optimizer="adam")
    run.fit(model, x, y, epochs=10, batch_size=4, probe=xv, score=lambda: binary_accuracy(output(model, xv), yv))
