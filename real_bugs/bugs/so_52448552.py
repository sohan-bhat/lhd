"""Cannot find the reason behind very low accuracy in my Convolutional Net model with Keras

library  Keras
symptom  the loss stays at 15.6455 and the accuracy at 0.0293 in both epochs
kind     input scale
defect   the images go into the network with raw pixels from 0 to 255
fix      pixels divided by 255
data     stand-in, 2,000 raw MNIST digits in the 28x28x1 size of the handwritten letters of the post
scale    all filters and units divided by 8
"""
from realbugs.kit import *


def program(fixed, run):
    (x, y), (xv, yv) = images("mnist", 2000, 1000)
    x, xv = [a[..., None].astype("float32") / (255 if fixed else 1) for a in (x, xv)]
    model = Sequential([
        Input(shape=(28, 28, 1)),
        layers.Conv2D(filters=4, kernel_size=(4, 4), strides=(1, 1), padding="same", activation="relu"),
        layers.MaxPooling2D(pool_size=(2, 2)),
        layers.Conv2D(filters=8, kernel_size=(4, 4), strides=(1, 1), padding="same", activation="relu"),
        layers.MaxPooling2D(pool_size=(2, 2), strides=(1, 1)),
        layers.Flatten(),
        layers.Dense(125, activation="relu"),
        layers.Dense(10, activation="softmax"),
    ])
    model.compile(loss="categorical_crossentropy", optimizer=keras.optimizers.SGD(learning_rate=0.05))
    run.watch(model, xv, lambda: accuracy(output(model, xv), yv))
    for epoch in run.epochs(10):
        model.fit(x, one_hot(y, 10), epochs=3, batch_size=128, verbose=0, callbacks=[run.batches()])
