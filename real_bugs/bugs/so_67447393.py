"""Twitter Sentiment Analysis Constant Zero (0.0000e+00) Loss value

library  Keras
symptom  the loss is 0 and the validation accuracy stays at 0.465 in all epochs
kind     loss
defect   categorical_crossentropy with a sigmoid on a single output
fix      binary_crossentropy
data     stand-in, 800 generated tweets of 5 to 15 words with two moods, and generated word vectors
"""
from realbugs.kit import *


def tweets(count):
    """Word numbers, the mood of each tweet, and word vectors that are near for words of one mood."""
    rng = np.random.default_rng(0)
    side = np.repeat([0, 1, -1, 0], [1, 100, 100, 400])[:, None]
    vectors = side * rng.normal(0, 0.3, 50) + rng.normal(0, 0.4, (601, 50))
    vectors[0] = 0
    mood = rng.integers(0, 2, count)
    texts = []
    for good in mood:
        length = rng.integers(5, 16)
        own, other = rng.integers(1, 101, length) + 100 * (1 - good), rng.integers(201, 601, length)
        texts.append(np.where(rng.random(length) < 0.4, own, other))
    return keras.utils.pad_sequences(texts, 15), mood[:, None].astype(np.float32), vectors


def program(fixed, run):
    x, y, embedding_matrix = tweets(1200)
    (x, y), (xv, yv) = split(x, y, 1 / 3)
    model = Sequential([
        Input(shape=(15,), dtype="int32"),
        layers.Embedding(601, 50),
        layers.Dropout(0.5),
        layers.LSTM(100, dropout=0.2, recurrent_dropout=0.2),
        layers.Dense(1, activation="sigmoid"),
    ])
    model.layers[0].set_weights([embedding_matrix])
    model.compile(loss="binary_crossentropy" if fixed else "categorical_crossentropy", optimizer="adam")
    run.fit(model, x, y, epochs=20, batch_size=32, probe=xv, score=lambda: binary_accuracy(output(model, xv), yv))
