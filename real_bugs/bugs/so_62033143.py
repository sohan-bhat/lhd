"""Significantly higher testing accuracy on mnist with keras than tensorflow.keras

library  Keras, TensorFlow 2.2
symptom  a test accuracy of 0.8337 after 12 epochs instead of 0.99 as with Keras
kind     learning rate
defect   the default learning rate of Adadelta is 0.001 in TensorFlow and 1.0 in Keras
fix      Adadelta with a learning rate of 1.0
data     same, 2,000 images of MNIST, with 1,536 steps instead of 5,628
scale    all filters and hidden units divided by 8, so 4 and 8 filters and 16 units
"""
from realbugs.kit import *


def program(fixed, run):
    (x, y), (xv, yv) = images("mnist", 2000, 1000)
    x, xv = [a.reshape(-1, 28, 28, 1).astype("float32") / 255 for a in (x, xv)]
    y = one_hot(y, 10)
    model = Sequential([
        Input(shape=(28, 28, 1)),
        layers.Conv2D(4, (3, 3), activation="relu"),
        layers.Conv2D(8, (3, 3), activation="relu"),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        layers.Flatten(),
        layers.Dense(16, activation="relu"),
        layers.Dropout(0.5),
        layers.Dense(10, activation="softmax"),
    ])
    optimizer = keras.optimizers.Adadelta(learning_rate=1.0 if fixed else 0.001)
    model.compile(loss="categorical_crossentropy", optimizer=optimizer)
    run.watch(model, xv, lambda: accuracy(output(model, xv), yv))
    for epoch in run.epochs(12):
        model.fit(x, y, epochs=8, batch_size=128, verbose=0, callbacks=[run.batches()])
