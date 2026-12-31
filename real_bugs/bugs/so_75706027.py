"""Model with MNIST gives poor accuracy and long training time when the data is loaded using tf.data

library  Keras, TensorFlow 2.10
symptom  validation accuracy of 0.45 after 50 epochs, while the training accuracy is 1.0
kind     data order
defect   the images are sorted by class, and the dataset is never shuffled
fix      the dataset is shuffled with a buffer of a quarter of the images
data     same, MNIST with 8,000 training rows and 10 epochs instead of 50
scale    all filters and units before the last layer divided by 8
"""
from realbugs.kit import *


def shuffle(count, buffer_size):
    """The order of the rows after dataset.shuffle(buffer_size), which draws from a buffer that the next rows fill."""
    buffer, order = list(range(buffer_size)), []
    for row in range(buffer_size, count):
        place = np.random.randint(buffer_size)
        order.append(buffer[place])
        buffer[place] = row
    np.random.shuffle(buffer)
    return np.array(order + buffer)


def program(fixed, run):
    (x, y), (xv, yv) = images("mnist", 8000, 1000)
    x, xv = [a.reshape(-1, 28, 28, 1).astype(np.float32) / 255 for a in (x, xv)]
    folders = np.argsort(y, kind="stable")  # the post reads one folder of images after the other
    x, y = x[folders], one_hot(y[folders], 10)
    model = Sequential([
        Input((28, 28, 1)),
        layers.Conv2D(filters=8, kernel_size=(3, 3), padding="same", activation="relu"),
        layers.Conv2D(filters=8, kernel_size=(3, 3), padding="same", strides=2, activation="relu"),
        layers.BatchNormalization(),
        layers.Conv2D(filters=16, kernel_size=(3, 3), padding="same", strides=2, activation="relu"),
        layers.Conv2D(filters=16, kernel_size=(3, 3), padding="same", strides=2, activation="relu"),
        layers.BatchNormalization(),
        layers.Conv2D(filters=32, kernel_size=(3, 3), padding="same", strides=2, activation="relu"),
        layers.MaxPooling2D(pool_size=(2, 2)),
        layers.BatchNormalization(),
        layers.Flatten(),
        layers.Dense(64, activation="relu"),
        layers.Dense(10, activation="softmax"),
    ])
    model.compile(loss="categorical_crossentropy", optimizer="adam")
    run.watch(model, xv, lambda: accuracy(output(model, xv), yv))
    for epoch in run.epochs(10):
        order = shuffle(8000, 2000) if fixed else np.arange(8000)
        model.fit(x[order], y[order], batch_size=128, shuffle=False, verbose=0, callbacks=[run.batches()])
