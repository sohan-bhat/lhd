"""Learning a simple majority-vote model with a neural network

library  Keras
symptom  the accuracy is only about 67 percent, on the training rows and on the test rows
kind     last activation
defect   a softmax on a single output always gives 1
fix      a sigmoid on the output and 300 epochs in place of 100
data     same, the 100 rows of the post, with one of the ten folds as the test rows
"""
from realbugs.kit import *


def program(fixed, run):
    X = np.array([[c == "1" for c in line] for line in [
        "1101111111011111111111111111111100011010111110010011111111111111011111110111111111111101111111111110",
        "0011111001000001011010001011000100010001110011011101111111110000111111001001001001110011011101111000",
        "0111101111010000000000111110001101000010110000101111010111100110010110000110011000001010000000000110"]])
    X = X.T
    y = np.sum(X, axis=1) > 1
    folds = np.repeat(range(10), 10)
    np.random.RandomState(123).shuffle(folds)
    X, y, train = X.astype(np.float32), y.astype(np.float32)[:, None], folds != 8
    model = Sequential([
        Input((3,)),
        layers.Dense(10, activation="relu"),
        layers.Dense(1, activation="sigmoid" if fixed else "softmax"),
    ])
    model.compile(optimizer="rmsprop", loss="binary_crossentropy")
    run.watch(model, X[~train], lambda: binary_accuracy(output(model, X[~train]), y[~train]))
    for epoch in run.epochs(10):
        model.fit(X[train], y[train], verbose=0, epochs=30 if fixed else 10, batch_size=int(np.sum(train) // 5 + 1),
                  callbacks=[run.batches()])
