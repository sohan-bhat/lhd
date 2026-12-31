"""Unexpected performance differences between keras and tensorflow.keras in python

library  Keras, TensorFlow 2.2
symptom  the autoencoder does not converge, and the recovered images look like noise
kind     learning rate
defect   the default learning rate of Adadelta is 0.001 in tf.keras and not 1.0
fix      Adadelta with a learning rate of 1.0
data     same, MNIST with 10,000 training rows, and 3,000 steps instead of 11,750
"""
from realbugs.kit import *


def program(fixed, run):
    (x, _), (xv, _) = images("mnist", 10000, 500)
    x, xv = [a.reshape(len(a), 784).astype("float32") / 255 for a in (x, xv)]
    input_image = Input(shape=(784,))
    encoded = layers.Dense(16, activation="relu")(input_image)
    decoded = layers.Dense(784, activation="sigmoid")(encoded)
    autoencoder = Model(input_image, decoded)
    optimizer = keras.optimizers.Adadelta(learning_rate=1.0 if fixed else 0.001)
    autoencoder.compile(optimizer=optimizer, loss="binary_crossentropy")
    run.watch(autoencoder, xv, lambda: minus_error(output(autoencoder, xv), xv))
    for epoch in run.epochs(15):
        autoencoder.fit(x, x, epochs=5, batch_size=256, shuffle=True, verbose=0, callbacks=[run.batches()])
