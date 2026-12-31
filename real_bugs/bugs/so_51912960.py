"""tf.keras.Model.fit does not train the model

library  Keras
symptom  the loss stays at 13.587 in all epochs
kind     last activation
defect   the output has no softmax, and the loss expects probabilities
fix      a softmax output
data     same, CIFAR-10 with raw pixels
"""
from realbugs.kit import *


def crossentropy(y, out):
    """sparse_categorical_crossentropy of TensorFlow 1, which cuts all outputs to the range from 0 to 1."""
    logs = keras.ops.log(keras.ops.clip(out, 1e-7, 1 - 1e-7))
    return keras.ops.sparse_categorical_crossentropy(keras.ops.reshape(y, (-1,)), logs, from_logits=True)


def program(fixed, run):
    (x, y), (xv, yv) = images("cifar10", 4000, 1000)
    x, xv = x.astype(np.float32), xv.astype(np.float32)
    model = Sequential([
        Input(shape=(32, 32, 3)),
        layers.Flatten(),
        layers.Dense(128, activation="relu"),
        layers.Dense(10, activation="softmax" if fixed else None),
    ])
    model.compile(optimizer="adam", loss=crossentropy)
    run.fit(model, x, y, epochs=10, batch_size=32, probe=xv, score=lambda: accuracy(output(model, xv), yv))
