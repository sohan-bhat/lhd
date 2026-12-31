"""Bidirectional LSTM gives Loss as NaN

library  Keras
symptom  the loss is nan and the accuracy is 0 in all ten epochs
kind     labels
defect   the tokenizer gives the four emotions the numbers 1 to 4, and the four outputs have the numbers 0 to 3
fix      class numbers from 0 to 3
data     stand-in, 960 generated tweets of 4 to 12 words with four emotions, and generated word vectors
scale    word vectors and units divided by 10
"""
from realbugs.kit import *


def tweets(count):
    """Word numbers with zeros at the end, the emotion of each tweet, and one vector for each word."""
    rng = np.random.default_rng(0)
    vectors = rng.normal(0, 0.3, (1001, 30))
    vectors[1:401] += np.repeat(rng.normal(0, 0.3, (4, 30)), 100, axis=0)  # 100 words belong to each emotion
    vectors[0] = 0
    emotion = rng.integers(0, 4, count)
    texts = []
    for number in emotion:
        length = rng.integers(4, 13)
        own, other = rng.integers(1, 101, length) + 100 * number, rng.integers(401, 1001, length)
        texts.append(np.where(rng.random(length) < 0.5, own, other))
    return keras.utils.pad_sequences(texts, 12, padding="post", truncating="post"), emotion, vectors


def crossentropy(y, p):
    """The loss of Keras, where TensorFlow gives NaN on a GPU for a class number without an output."""
    known = keras.ops.where(y < 4, 1.0, float("nan"))
    return known * keras.losses.sparse_categorical_crossentropy(keras.ops.minimum(y, 3), p)


def program(fixed, run):
    x, y, text_embedding = tweets(1200)
    (x, y), (xv, yv) = split(x, y, 0.2)
    model = Sequential([
        Input(shape=(12,), dtype="int32"),
        layers.Embedding(1001, 30, trainable=False),
        layers.Bidirectional(layers.LSTM(30)),
        layers.Dense(30, activation="tanh"),
        layers.Dense(4, activation="softmax"),
    ])
    model.layers[0].set_weights([text_embedding])
    model.compile(loss=crossentropy, optimizer="adam")
    run.watch(model, xv, lambda: accuracy(output(model, xv), yv))
    for epoch in run.epochs(10):
        model.fit(x, y if fixed else y + 1, epochs=2, verbose=0, callbacks=[run.batches()])
