"""keras sequential model returning loss: nan

library  Keras
symptom  the loss is nan in all 100 epochs, and all 179 test rows get class 0
kind     other
defect   one input column has missing values, and every calculation with a missing value gives nan
fix      every missing value is replaced by the mean of the column
data     stand-in, 712 generated training rows with 7 standardized columns, one with missing values
"""
from realbugs.kit import *


def table_with_gaps():
    """Rows of two classes in the shares of the post, where the third column has 177 missing values."""
    rng = np.random.default_rng(0)
    y = (rng.random(891) < 69 / 179).astype(np.float32)
    x = rng.normal(size=(891, 7)) + 0.6 * np.outer(2 * y - 1, [1, -1, 1, -1, 1, -1, 1])
    x[rng.permutation(891)[:177], 2] = np.nan
    return split(x, y, 0.2)


def program(fixed, run):
    (x, y), (xv, yv) = table_with_gaps()
    if fixed:
        mean = np.nanmean(x, axis=0)
        x, xv = [np.where(np.isnan(part), mean, part) for part in (x, xv)]
    classifier = Sequential([
        Input((7,)),
        layers.Dense(6, kernel_initializer="uniform", activation="relu"),
        layers.Dense(6, kernel_initializer="uniform", activation="relu"),
        layers.Dense(1, kernel_initializer="uniform", activation="sigmoid"),
    ])
    classifier.compile(optimizer="adam", loss="binary_crossentropy")
    run.watch(classifier, xv, lambda: binary_accuracy(output(classifier, xv), yv))
    for epoch in run.epochs(15):
        classifier.fit(x, y[:, None], batch_size=10, epochs=3, verbose=0, callbacks=[run.batches()])
