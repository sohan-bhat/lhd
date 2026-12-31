"""Tensorflow autoencoder loss not converging

library  Keras, TensorFlow 2
symptom  the validation loss stays above 0.6
kind     optimizer
defect   the adadelta optimizer, which makes only tiny steps with the default settings of TensorFlow 2
fix      the adam optimizer
data     same, 10,000 MNIST images with pixels from 0 to 1
"""
from realbugs.kit import *


def program(fixed, run):
    (x, _), (xv, _) = images("mnist", 10000, 1000)
    x, xv = [a.reshape(-1, 784).astype(np.float32) / 255 for a in (x, xv)]
    input_img = Input(shape=(784,))
    encoded = layers.Dense(32, activation="relu")(input_img)
    decoded = layers.Dense(784, activation="sigmoid")(encoded)
    autoencoder = Model(input_img, decoded)
    autoencoder.compile(optimizer="adam" if fixed else "adadelta", loss="binary_crossentropy")
    run.watch(autoencoder, xv, lambda: minus_error(output(autoencoder, xv), xv))
    for epoch in run.epochs(15):
        autoencoder.fit(x, x, epochs=4, batch_size=256, verbose=0, callbacks=[run.batches()])
