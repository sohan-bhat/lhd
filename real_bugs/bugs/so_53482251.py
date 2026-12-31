"""How to Convert Keras Prediction Output to desired Binary Value

library  Keras
symptom  all 65 outputs stay below 0.5, so every predicted bit is 0
kind     last activation
defect   a softmax over 65 separate bits, which forces the sum of all outputs to 1
fix      a sigmoid output
data     stand-in, 4,000 MD5 codes of generated words with up to 13 letters
"""
import hashlib

from realbugs.kit import *

LETTERS = "abcdefghijklmnopqrstuvwxyz "
SHARES = np.array([8.2, 1.5, 2.8, 4.3, 12.7, 2.2, 2.0, 6.1, 7.0, 0.2, 0.8, 4.0, 2.4,
                   6.7, 7.5, 1.9, 0.1, 6.0, 6.3, 9.1, 2.8, 1.0, 2.4, 0.2, 2.0, 0.1])


def samples(count):
    rng = np.random.default_rng(0)
    x, y = [], []
    for _ in range(count):
        word = "".join(rng.choice(list(LETTERS[:26]), rng.integers(3, 14), p=SHARES / SHARES.sum()))
        x.append([ord(c) / 256 for c in hashlib.md5(word.encode()).hexdigest()])
        y.append([int(bit) for c in word.ljust(13) for bit in f"{LETTERS.index(c):05b}"])
    return split(np.array(x), np.array(y, dtype=np.float32), 0.2)


def program(fixed, run):
    (x, y), (xv, yv) = samples(5000)
    model = Sequential([
        Input((32,)),
        layers.Dense(32, activation="relu"),
        layers.Dense(20, activation="relu"),
        layers.Dense(65, activation="sigmoid" if fixed else "softmax"),
    ])
    model.compile(keras.optimizers.Adam(learning_rate=0.001), loss="binary_crossentropy")
    run.watch(model, xv, lambda: binary_accuracy(output(model, xv), yv))
    for epoch in run.epochs(15):
        model.fit(x, y, batch_size=1000, epochs=30, shuffle=True, verbose=0, callbacks=[run.batches()])
