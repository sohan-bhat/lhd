"""Very simple Keras binary classification doesn't work

library  Keras
symptom  only about 50 percent classification accuracy
kind     last activation
defect   a sigmoid on two outputs with binary_crossentropy, raw inputs of 5 and 6, and only 20 epochs
fix      a softmax with categorical_crossentropy, inputs divided by the maximum of 6, and 100 epochs
data     same, the 200 lists of the post
"""
from sklearn.model_selection import train_test_split

from realbugs.kit import *


def program(fixed, run):
    x = np.array([[5] * 20] * 100 + [[6] * 20] * 100, dtype=np.float32)
    y = np.array([1] * 100 + [0] * 100, dtype=np.float32)
    if fixed:
        x /= x.max()
    x, xv, y, yv = train_test_split(x, y, test_size=0.20, random_state=42)
    model = Sequential([
        Input((20,)),
        layers.Dense(10, kernel_initializer="random_normal", activation="relu"),
        layers.Dense(5, kernel_initializer="random_normal", activation="relu"),
        layers.Dense(2, kernel_initializer="random_normal", activation="softmax" if fixed else "sigmoid"),
    ])
    model.compile(loss="categorical_crossentropy" if fixed else "binary_crossentropy", optimizer="adam")
    run.watch(model, xv, lambda: accuracy(output(model, xv), yv))
    for epoch in run.epochs(20):
        model.fit(x, one_hot(y, 2), batch_size=10, epochs=5 if fixed else 1, verbose=0, callbacks=[run.batches()])
