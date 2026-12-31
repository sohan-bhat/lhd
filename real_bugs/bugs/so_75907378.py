"""Why does LSTM produce NaN losses?

library  Keras
symptom  the loss is nan and the network predicts only nan
kind     hidden activation
defect   two Dropout layers stand in the places of the activation and the recurrent activation of the LSTM
fix      the options dropout=0.2 and recurrent_dropout=0.2, so the LSTM has tanh and sigmoid
data     stand-in, 800 generated tweets of 10 to 40 words with two moods, and generated word vectors
scale    texts of 40 words instead of 79
"""
from realbugs.kit import *


def tweets(count):
    """Word numbers, the mood of each tweet, and word vectors that are near for words of one mood."""
    rng = np.random.default_rng(0)
    side = np.repeat([0, 1, -1, 0], [1, 100, 100, 400])[:, None]
    vectors = side * rng.normal(0, 0.3, 100) + rng.normal(0, 0.4, (601, 100))
    vectors[0] = 0
    mood = rng.integers(0, 2, count)
    texts = []
    for sarcastic in mood:
        length = rng.integers(10, 41)
        own, other = rng.integers(1, 101, length) + 100 * (1 - sarcastic), rng.integers(201, 601, length)
        texts.append(np.where(rng.random(length) < 0.4, own, other))
    return keras.utils.pad_sequences(texts, 40), mood[:, None].astype(np.float32), vectors


def program(fixed, run):
    x, y, embed_matrix = tweets(1200)
    (x, y), (xv, yv) = split(x, y, 1 / 3)
    if fixed:
        lstm = layers.LSTM(64, dropout=0.2, recurrent_dropout=0.2)
    else:
        lstm = layers.LSTM(64, layers.Dropout(0.2), layers.Dropout(0.2))
    model = Sequential([
        Input(shape=(40,), dtype="int32"),
        layers.Embedding(601, 100, trainable=False),
        lstm,
        layers.Dense(64, activation="relu"),
        layers.Dense(1, activation="sigmoid"),
    ])
    model.layers[0].set_weights([embed_matrix])
    model.compile(loss="binary_crossentropy", optimizer=keras.optimizers.Adam(learning_rate=0.001))
    run.fit(model, x, y, epochs=10, batch_size=32, probe=xv, score=lambda: binary_accuracy(output(model, xv), yv))
