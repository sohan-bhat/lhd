"""How do I go from Pandas DataFrame to Tensorflow BatchDataset for NLP?

library  Keras, TensorFlow 2.0
symptom  a negative loss and an accuracy of 0
kind     labels
defect   the labels are not 0 and 1, but binary_crossentropy needs 0 and 1
fix      the labels are converted to 0 and 1
data     stand-in, 8,000 IMDB reviews of 118 words, with 0 and 4 as the labels before the fix
"""
from realbugs.kit import *


def program(fixed, run):
    (x, y), (xv, yv) = reviews(words=5000, length=118, train=8000, test=2000)
    # The post does not show the labels, and 0 and 4 give the negative loss and the accuracy of 0
    labels = (y if fixed else y * 4).astype(np.float32)
    model = Sequential([
        Input(shape=(118,), dtype="int32"),
        layers.Embedding(5000, 16),
        layers.GlobalAveragePooling1D(),
        layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(optimizer="adam", loss="binary_crossentropy")
    run.fit(model, x, labels[:, None], epochs=15, batch_size=64, probe=xv,
            score=lambda: binary_accuracy(output(model, xv), yv))
