"""Keras always predicting the same output

library  Keras
symptom  every text is predicted as Weather with at least 80 percent confidence
kind     labels
defect   the class names are hashed, so nearly all four classes get the number 1
fix      a different number for each class
data     stand-in, 2,500 generated texts as rows of 0 and 1 with the class shares of the post
scale    1,000 words instead of 10,000
"""
from realbugs.kit import *


def texts():
    """Each row marks the words of one text, and each topic uses 50 of the words more often."""
    rng = np.random.default_rng(0)
    topic = rng.choice(4, 2500, p=[0.42, 0.06, 0.475, 0.045])  # News, Weather, Sport, Economy
    chance = np.full((4, 1000), 0.02)
    for i in range(4):
        chance[i, 50 * i:50 * i + 50] = 0.2
    return split((rng.random((2500, 1000)) < chance[topic]).astype(np.float32), topic, 0.2)


def program(fixed, run):
    (x, y), (xv, yv) = texts()
    labels = y if fixed else np.array([1, 1, 1, 2])[y]
    model = Sequential([
        Input(shape=(1000,)),
        layers.Dense(512),
        layers.Dropout(0.5),
        layers.Dense(4),
        layers.Activation("softmax"),
    ])
    model.compile(loss="categorical_crossentropy", optimizer="adam")
    run.fit(model, x, one_hot(labels, 4), epochs=15, batch_size=32, probe=xv,
            score=lambda: accuracy(output(model, xv), yv))
