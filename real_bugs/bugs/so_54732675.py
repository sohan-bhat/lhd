"""Python Keras Prediction returning nan

library  Keras
symptom  the loss is nan, the accuracy is 0, and every prediction is nan
kind     labels
defect   the class numbers go from 1 to 20, and the 20 outputs have the numbers 0 to 19
fix      class numbers from 0 to 19
data     same, the 20 cities of the post, with the 1,900 steps of the answer instead of 50
"""
from realbugs.kit import *

CITIES = np.array([
    [60.1695213, 24.9354496], [60.2052002, 24.6522007], [61.4991112, 23.7871208], [64.222176, 27.72785],
    [60.4514809, 22.2686901], [65.0123596, 25.4681606], [60.9826698, 25.6615105], [62.8923798, 27.6770306],
    [62.2414703, 25.7208805], [61.4833298, 21.7833309], [61.0587082, 28.1887093], [63.0960007, 21.6157703],
    [60.4664001, 26.9458199], [62.601181, 29.7631607], [60.9959602, 24.4643402], [60.3923302, 25.6650696],
    [61.6885681, 27.2722702], [65.579287, 24.196943], [65.986503, 28.692848], [61.1272392, 21.5112705]])


def normalize(value, highest, lowest):
    return (value - (lowest - 0.01)) * (0.99 - 0.01) / ((highest - 0.01) - (lowest - 0.01)) + 0.01


def crossentropy(y, p):
    """The loss of Keras, where TensorFlow gives NaN on a GPU for a class number without an output."""
    known = keras.ops.where(y < 20, 1.0, float("nan"))
    return known * keras.losses.sparse_categorical_crossentropy(keras.ops.minimum(y, 19), p)


def program(fixed, run):
    x = normalize(CITIES, np.array([65.986503, 29.7631607]), np.array([60.1695213, 21.5112705])).astype(np.float32)
    y = np.arange(20) if fixed else np.arange(1, 21)
    model = Sequential([
        Input(shape=(2,)),
        layers.Dense(10, activation="relu"),
        layers.Dense(20, activation="softmax"),
    ])
    model.compile(optimizer="adam", loss=crossentropy)
    # The post asks for the number of the same 20 cities, and one batch holds all cities.
    run.watch(model, x, lambda: accuracy(output(model, x), y))
    for epoch in run.epochs(20):
        for step in range(95):
            model.train_on_batch(x, y)
            run.batch()
