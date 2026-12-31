"""Understanding why my binary classification is approaching 50% accuracy using TensorFlow and Keras

library  Keras
symptom  the accuracy is 0.518 and the loss 7.69 on the 1,000 training rows after 2,588 epochs
kind     input scale
defect   raw features of very different size, such as file sizes and time stamps
fix      normalized features, here with the mean and the standard deviation of each column
data     stand-in, 1,000 generated files with the 2,351 columns and the units of the EMBER table, for 200 epochs
"""
from realbugs.kit import *


def program(fixed, run):
    # Most columns are small shares and counts. Columns 616 and 617 hold sizes in bytes, column 626 a time stamp.
    scale, shift = np.full(2351, 0.003), np.full(2351, 0.1)
    scale[[616, 617, 626]] = 5e4, 5e4, 1e7
    shift[[616, 617, 626]] = 1.5e6, 1.5e6, 1.4e9
    (x, y), (xv, yv) = classes(2000, 2351, spread=10, scale=scale, shift=shift, test=0.5)
    if fixed:
        mean, std = x.mean(axis=0), x.std(axis=0)
        x, xv = (x - mean) / std, (xv - mean) / std
    model = Sequential()
    model.add(Input((2351,)))
    model.add(layers.Dense(100, activation="relu"))
    model.add(layers.Dropout(0.5))
    model.add(layers.Dense(1, activation="sigmoid"))
    model.compile(optimizer="adam", loss="binary_crossentropy")
    run.watch(model, xv, lambda: binary_accuracy(output(model, xv), yv))
    for epoch in run.epochs(10):
        model.fit(x, y[:, None], epochs=20, batch_size=100, verbose=0, callbacks=[run.batches()])
