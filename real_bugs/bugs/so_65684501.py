"""Training dosen't progress for repeating sequences of 2bit x 12

library  Keras
symptom  the loss stays at 0.13, although all sequences repeat the same three rows
kind     last activation
defect   a relu output and mse for bits, and targets of shape (n, 1, 12) for outputs of shape (n, 12)
fix      a sigmoid output, binary_crossentropy, and np.squeeze for the targets
data     same, the three rows of the post repeated 100 times, with 6,415 windows for the training
"""
from realbugs.kit import *


def program(fixed, run):
    temp = [[1, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0],
            [1, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0],
            [0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 1]]
    line = np.tile(temp, (100, 1)).astype(np.float32)
    x = np.stack([line[i:i + 3] for i in range(297)] * 27)
    y = np.stack([line[i + 3:i + 4] for i in range(297)] * 27)
    (x, y), (xv, yv) = split(x, y, 0.2)
    model = Sequential()
    model.add(Input(shape=(3, 12)))
    model.add(layers.SimpleRNN(512, return_sequences=False))
    model.add(layers.Dense(512, activation="relu"))
    model.add(layers.Dense(12, activation="sigmoid" if fixed else "relu"))
    opt = keras.optimizers.Adam(learning_rate=0.001)
    model.compile(loss="binary_crossentropy" if fixed else "mse", optimizer=opt)
    run.fit(model, x, np.squeeze(y) if fixed else y, epochs=10, probe=xv,
            score=lambda: minus_error(output(model, xv), yv))
