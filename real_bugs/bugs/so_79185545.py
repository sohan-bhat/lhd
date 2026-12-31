"""Multiclass classifier using Keras from 'Deep Learning with Python' yields very different accuracy compared to what's in the textbook

library  Keras 3.6
symptom  the training accuracy stays below 50 percent, and the textbook has more than 95 percent
kind     other
defect   the return stands inside the loop, so only the first row gets words and all other rows stay at 0
fix      the return comes after the loop
data     same, the Reuters news with 10,000 words and all 8,982 training rows
"""
from realbugs.kit import *


def vectorize_sequences(sequences, fixed, dimension=10000):
    results = np.zeros((len(sequences), dimension), dtype=np.float32)
    for i, sequence in enumerate(sequences):
        results[i, sequence[sequence > 0]] = 1
        if not fixed:
            return results
    return results


def program(fixed, run):
    (x, y), (xv, yv) = reviews(10000, 2400, 8982, 1000, name="reuters")
    x, xv = vectorize_sequences(x, fixed), vectorize_sequences(xv, fixed)
    y = one_hot(y, 46)
    model = Sequential([
        Input(shape=(10000,)),
        layers.Dense(64, activation="relu"),
        layers.Dense(64, activation="relu"),
        layers.Dense(46, activation="softmax"),
    ])
    model.compile(optimizer="rmsprop", loss="categorical_crossentropy")
    # The first 1,000 rows are the validation rows of the post.
    run.fit(model, x[1000:], y[1000:], epochs=10, batch_size=512, probe=xv,
            score=lambda: accuracy(output(model, xv), yv))
