"""Binary classification using Keras always give wrong predictions: The acc is always 0.5

library  Keras, TensorFlow 1.13
symptom  the accuracy stays at 0.5000 and the loss at 8.0590, and every output is 0
kind     last activation
defect   a sigmoid of very large values is exactly 0 or 1, so the loss has no gradient
fix      no activation on the last layer, and a binary loss with from_logits=True
data     same, the generator of the post with numbers around 1.75 and 100.75, 2,000 rows instead of 20,000
"""
from realbugs.kit import *


def program(fixed, run):
    rng = np.random.default_rng(0)
    x = np.round(rng.normal(1.75, 0.2, size=(1200, 1024)), 2)
    x2 = np.round(rng.normal(100.75, 0.2, size=(1200, 1024)), 2)
    labels = np.repeat([0.0, 1.0], 1200)[:, None]
    (x, y), (xv, yv) = split(np.vstack((x, x2)), labels, 1 / 6)
    model = Sequential([
        Input((1024,)),
        layers.Dense(1024, activation="relu"),
        layers.Dropout(0.05),
        layers.Dense(1024, activation="relu"),
        layers.Dropout(0.05),
        layers.Dense(1, activation=None if fixed else "sigmoid"),
    ])
    loss = keras.losses.BinaryCrossentropy(from_logits=True) if fixed else "binary_crossentropy"
    model.compile(optimizer="rmsprop", loss=loss)
    run.fit(model, x, y, epochs=10, batch_size=32, probe=xv,
            score=lambda: binary_accuracy(output(model, xv), yv, cut=0 if fixed else 0.5))
