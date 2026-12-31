"""Batch Norm & Input Norm Comparisons

library  Keras
symptom  with batch normalization the loss stays at 0.69 and the accuracy at 0.50 for 10 epochs
kind     dropout or normalization
defect   batch normalization comes after the tanh, where raw inputs up to 25,000 give only 1 or minus 1
fix      batch normalization between the weights and the tanh
data     same, every third of the 25,000 numbers of the post
"""
from realbugs.kit import *


def program(fixed, run):
    X = np.arange(25000, dtype=np.float32)[::3, None]
    (x, y), (xv, yv) = split(X, (X >= 12500).astype(np.float32))
    input_1 = Input(shape=(1,))
    if fixed:
        dense_1 = layers.Dense(20)(input_1)
        dense_1 = layers.BatchNormalization()(dense_1)
        dense_1 = layers.Activation("tanh")(dense_1)
    else:
        dense_1 = layers.Dense(20, activation="tanh")(input_1)
        dense_1 = layers.BatchNormalization()(dense_1)
    output_1 = layers.Dense(1, activation="sigmoid")(dense_1)
    model = Model(inputs=input_1, outputs=output_1)
    model.compile(loss="binary_crossentropy", optimizer="adam")
    run.fit(model, x, y, epochs=10, batch_size=20, probe=xv, score=lambda: binary_accuracy(output(model, xv), yv))
