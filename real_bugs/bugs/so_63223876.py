"""Keras model not learning after training

library  Keras
symptom  every new sentence gets the same probability, although the accuracy is 94 percent
kind     last activation
defect   a sigmoid on two outputs with sparse_categorical_crossentropy
fix      a softmax on the two outputs
data     stand-in, 1,000 IMDB reviews with the 2,000 most frequent words
scale    texts of 50 words instead of 300
"""
from realbugs.kit import *


def program(fixed, run):
    (x, y), (xv, yv) = reviews(2000, 50, 1000, 1000)
    model = Sequential([
        Input((50,)),
        layers.Embedding(2000, 30),
        layers.BatchNormalization(),
        layers.Activation("tanh"),
        layers.Dropout(0.5),
        layers.Bidirectional(layers.LSTM(32)),
        layers.BatchNormalization(),
        layers.Activation("tanh"),
        layers.Dropout(0.5),
        layers.Dense(2, activation="softmax" if fixed else "sigmoid"),
    ])
    model.compile(loss="sparse_categorical_crossentropy", optimizer="adam")
    run.watch(model, xv, lambda: accuracy(output(model, xv), yv))
    for epoch in run.epochs(15):
        model.fit(x, y, batch_size=256, epochs=4, verbose=0, callbacks=[run.batches()])
