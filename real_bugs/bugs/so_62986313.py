"""keras 2.4. producing completely different output than 2.3.1

library  Keras 2.4.3
symptom  the decoded images are close to garbage after 50 epochs, against good images in Keras 2.3.1
kind     learning rate
defect   the default learning rate of Adadelta is 0.001 in this version and was 1.0 before
fix      Adadelta with a learning rate of 1.0
data     same, 10,000 images of MNIST for the 50 epochs of the post
"""
from realbugs.kit import *


def program(fixed, run):
    (x, _), (xv, _) = images("mnist", 10000, 1000)
    x, xv = [a.reshape(-1, 784).astype(np.float32) / 255 for a in (x, xv)]
    input_img = Input(shape=(784,))
    encoded = layers.Dense(32, activation="relu")(input_img)
    decoded = layers.Dense(784, activation="sigmoid")(encoded)
    autoencoder = Model(input_img, decoded)
    autoencoder.compile(optimizer=keras.optimizers.Adadelta(learning_rate=1.0 if fixed else 0.001),
                        loss="binary_crossentropy")
    run.watch(autoencoder, xv, lambda: minus_error(output(autoencoder, xv), xv))
    for epoch in run.epochs(10):
        autoencoder.fit(x, x, epochs=5, batch_size=200, verbose=0, callbacks=[run.batches()])
