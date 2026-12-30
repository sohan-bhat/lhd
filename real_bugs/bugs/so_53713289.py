"""Train LSTM with probabilistic labels

library  Keras
symptom  the accuracy stays near 50 percent and all test rows get a constant value
kind     data order
defect   zeros are added after the words, so the LSTM ends with a long run of zeros
fix      zeros are added before the words
data     stand-in, 1,000 generated comments with the share of yes votes of ten users as the label
scale    word vectors with 100 numbers instead of 500
"""
from realbugs.kit import *


def comments():
    """Comments of 5 to 15 words, and word vectors that are near for words of one opinion."""
    rng = np.random.default_rng(0)
    side = np.repeat([0, 1, -1, 0], [1, 60, 60, 80])[:, None]
    table = 0.3 * (side * rng.normal(size=100) + rng.normal(size=(201, 100)))
    table[0] = 0
    share = rng.beta(0.5, 0.5, 1500)
    texts = []
    for yes in share:
        count = rng.integers(5, 16)
        opinion = np.where(rng.random(count) < yes, rng.integers(1, 61, count), rng.integers(61, 121, count))
        texts.append(np.where(rng.random(count) < 0.5, opinion, rng.integers(121, 201, count)))
    return texts, rng.binomial(10, share) / 10, table


def program(fixed, run):
    texts, y, table = comments()
    x = keras.utils.pad_sequences(texts, 120, padding="pre" if fixed else "post")
    (x, y), (xv, yv) = split(x, y, 1 / 3)
    model = Sequential([
        Input(shape=(120,), dtype="int32"),
        layers.Embedding(201, 100, trainable=False),
        layers.LSTM(64),
        layers.Dense(64, activation="sigmoid"),
        layers.Dense(1, activation="sigmoid"),
    ])
    model.layers[0].set_weights([table])
    model.compile(loss="mse", optimizer="adam")
    run.fit(model, x, y, epochs=12, batch_size=128, probe=xv, score=lambda: binary_accuracy(output(model, xv), yv))
