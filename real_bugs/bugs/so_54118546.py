"""Keras RNN (GRU, LSTM) produces plateau and then improvement

library  Keras
symptom  the loss and the accuracy stay the same up to about epoch 17 of 50 and only then improve
kind     learning rate
defect   the default learning rate of 0.001 of RMSprop is too low
fix      a higher learning rate, here 0.01
data     stand-in, 2,061 IMDB texts of 30 words, and the first 12 of the 50 epochs
"""
from realbugs.kit import *


def program(fixed, run):
    (x, y), (xv, yv) = reviews(words=5000, length=30, train=2061, test=1000)
    model = Sequential([
        Input((30,)),
        layers.Embedding(input_dim=5000, output_dim=32),
        layers.GRU(units=32, reset_after=False),
        layers.Dense(units=1, activation="sigmoid"),
    ])
    model.compile(optimizer=keras.optimizers.RMSprop(learning_rate=0.01 if fixed else 0.001),
                  loss="binary_crossentropy")
    run.fit(model, x, y, epochs=12, batch_size=128, validation_split=0.2, probe=xv,
            score=lambda: binary_accuracy(output(model, xv), yv))
