"""Why does neural net optimizer change from SGD to Adam lead to massive decrease in accuracies?

library  Keras
symptom  with Adam the validation accuracy is 22.25 percent at every epoch, and SGD reaches about 80 percent
kind     learning rate
defect   the default learning rate of 0.001 does not fit Adam in this network
fix      a lower learning rate for Adam, here 0.00003 from the list of the answer
data     stand-in, 1,600 raw images of three CIFAR-10 classes, where one class has 22.25 percent
"""
from realbugs.kit import *


def three_classes(x, y, count):
    """Planes, cars and frogs in the shares of the post."""
    rows = [np.flatnonzero(y == label)[:round(count * share)] for label, share in ((0, 0.2225), (1, 0.3888), (6, 0.3888))]
    return x[np.concatenate(rows)].astype(np.float32), np.repeat(range(3), [len(r) for r in rows])


def program(fixed, run):
    train, test = images("cifar10", 10000, 4000)
    (x_train, y_train), (x_test, y_test) = three_classes(*train, 1600), three_classes(*test, 800)
    dropout_prob = 0.2
    model = Sequential([
        Input(shape=(32, 32, 3)),
        layers.Conv2D(filters=16, kernel_size=(3, 3)),
        layers.Conv2D(filters=32, kernel_size=(3, 3)),
        layers.MaxPooling2D(pool_size=(2, 2)),
        layers.Dropout(dropout_prob),
        layers.Flatten(),
        layers.Dense(128, activation="relu"),
        layers.Dropout(dropout_prob),
        layers.Dense(64, activation="relu"),
        layers.Dropout(dropout_prob),
        layers.Dense(32, activation="relu"),
        layers.Dense(3, activation="softmax"),
    ])
    opt = keras.optimizers.Adam(learning_rate=0.00003 if fixed else 0.001)
    model.compile(loss="categorical_crossentropy", optimizer=opt)
    run.fit(model, x_train, one_hot(y_train, 3), batch_size=32, epochs=20, probe=x_test,
            score=lambda: accuracy(output(model, x_test), y_test))
