"""Low validation accuracy with Keras `fit_generator` but not with `fit`

library  Keras
symptom  the validation accuracy is 0.4941 in every epoch, as if only one class was predicted
kind     data order
defect   the file has all rows of class 1 first and then all rows of class 0
fix      the rows are in random order in the file
data     stand-in, 5,000 IMDB reviews as rows of 2,581 columns with 1 for each word of the review
"""
from realbugs.kit import *


def columns(numbers):
    rows = np.zeros((len(numbers), 2581), dtype=np.float32)
    np.put_along_axis(rows, numbers, 1, axis=1)
    return rows


def program(fixed, run):
    (x, y), (xv, yv) = reviews(words=2581, length=200, train=5000, test=1000)
    x, xv = columns(x), columns(xv)
    order = np.random.default_rng(0).permutation(len(y)) if fixed else np.argsort(y == 0, kind="stable")
    x, y = x[order], y[order].astype(np.float32)
    input_layer = Input(shape=(2581,))
    hidden_layer = layers.Dense(512, activation="relu")(input_layer)
    output_layer = layers.Dense(1, activation="sigmoid")(hidden_layer)
    model = Model(inputs=[input_layer], outputs=[output_layer])
    model.compile(optimizer="rmsprop", loss="binary_crossentropy")
    run.watch(model, xv, lambda: binary_accuracy(output(model, xv), yv))
    for epoch in run.epochs(10):
        for part in range(4):  # the generator loads the file in 4 parts and shuffles the batches of each part
            batches = np.split(np.arange(part * 1250, (part + 1) * 1250), range(128, 1250, 128))
            for i in np.random.permutation(len(batches)):
                model.train_on_batch(x[batches[i]], y[batches[i]])
                run.batch()
