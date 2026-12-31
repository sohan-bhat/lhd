"""Why is the neural network not learning the curve?

library  Keras, TensorFlow 2
symptom  the output does not follow the target curve
kind     labels
defect   all targets are between minus 1 and 0, and a sigmoid output is between 0 and 1
fix      targets between 0 and 1, which are the same curve with the opposite sign
data     same, the 111 points of the post, with 300 epochs because the post does not show the number
"""
from realbugs.kit import *


def program(fixed, run):
    f = lambda x: -1 / (np.exp(10 * x) + 1)
    sign = -1 if fixed else 1
    x, xv = np.linspace(-1, 1, 111)[:, None], np.linspace(-1, 1, 11)[:, None]
    model = Sequential([Input(shape=(1,)), layers.Dense(1, activation="sigmoid", use_bias=True)])
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=0.01), loss="mse")
    # The fixed network learns the curve with the opposite sign, so the score turns the sign of the output back.
    run.watch(model, xv, lambda: minus_error(sign * output(model, xv), f(xv)))
    for epoch in run.epochs(15):
        model.fit(x, sign * f(x), epochs=20, verbose=0, callbacks=[run.batches()])
