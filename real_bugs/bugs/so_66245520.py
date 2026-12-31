"""training on imdb dataset with tensorflow2/keras give strange result

library  Keras, TensorFlow 2
symptom  the loss is 0 and the accuracy stays at 0.5 for all 5 epochs
kind     loss
defect   categorical_crossentropy for a single output with no activation
fix      BinaryCrossentropy(from_logits=True)
data     same, 10,000 IMDB reviews with 1,000 words and a length of 50, for 12 epochs
"""
from realbugs.kit import *


def program(fixed, run):
    (x, y), (xv, yv) = reviews(1000, 50, 10000, 2000)
    model = Sequential([
        Input((50,), dtype="int32"),
        layers.Embedding(1000 + 1, 16),
        layers.GlobalAveragePooling1D(),
        layers.Dropout(0.2),
        layers.Dense(256, activation="relu"),
        layers.Dropout(0.2),
        layers.Dense(1),
    ])
    loss = keras.losses.BinaryCrossentropy(from_logits=True) if fixed else "categorical_crossentropy"
    model.compile(optimizer="adam", loss=loss)
    run.fit(model, x, y, epochs=12, batch_size=32, probe=xv,
            score=lambda: binary_accuracy(output(model, xv), yv, cut=0))
