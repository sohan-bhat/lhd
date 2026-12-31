"""ReLU vs sigmoid in mnist example

library  Keras
symptom  the accuracy is less than 50 percent with relu in place of the sigmoid, which gives 95 percent
kind     input scale
defect   raw pixels from 0 to 255 go into the network with relu
fix      all pixels divided by 255
data     same, 10,000 images of MNIST
"""
from realbugs.kit import *


def program(fixed, run):
    (x, y), (xv, yv) = images("mnist", 10000, 1000)
    x, xv = x.reshape(-1, 784).astype(np.float32), xv.reshape(-1, 784).astype(np.float32)
    if fixed:
        x, xv = x / 255, xv / 255
    model = Sequential([
        Input((784,)),
        layers.Dense(100),
        layers.Activation("relu"),
        layers.Dense(10),
        layers.Activation("softmax"),
    ])
    model.compile(loss="categorical_crossentropy", optimizer="sgd")
    run.fit(model, x, one_hot(y, 10), batch_size=100, epochs=15,
            probe=xv, score=lambda: accuracy(output(model, xv), yv))
