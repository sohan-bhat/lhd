"""Why is ImageDataGenerator() performing poorly?

library  Keras, TensorFlow 1.13 or older, because the loss of the post stays near 15
symptom  the training loss stays at around 15 and the accuracy is barely 10 percent
kind     input scale
defect   the image generator gives raw pixels from 0 to 255
fix      pixels divided by 255
data     stand-in, 2,000 gray images of CIFAR-10 with 10 classes
scale    images of 32x32 for 100x100
"""
from realbugs.kit import *


def program(fixed, run):
    (x, y), (xv, yv) = images("cifar10", 2000, 1000)
    x, xv = [(a @ np.array([0.299, 0.587, 0.114]))[..., None].astype(np.float32) for a in (x, xv)]
    if fixed:
        x, xv = x / 255, xv / 255
    model = Sequential([Input((32, 32, 1))])
    for _ in range(3):
        model.add(layers.Conv2D(32, (3, 3)))
        model.add(layers.Activation("relu"))
        model.add(layers.MaxPooling2D(pool_size=(2, 2)))
        model.add(layers.Dropout(0.5))
    model.add(layers.Flatten())
    model.add(layers.Dense(10, activation="softmax"))
    model.compile(loss="sparse_categorical_crossentropy", optimizer="adam")
    run.fit(model, x, y, batch_size=32, epochs=20, probe=xv, score=lambda: accuracy(output(model, xv), yv))
