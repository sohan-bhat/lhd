"""Same code, very different accuracy on windows/ubuntu (Keras/Tensorflow)

library  Keras 2.0.5
symptom  on Ubuntu the loss is 0 and does not change, with an accuracy of 98 percent against 17 on Windows
kind     labels
defect   the class numbers in a csv file from Windows are not encoded on Linux, so all one-hot rows are 0
fix      a csv file saved for Linux, which gives the right one-hot rows
data     stand-in, 600 generated hours with a daily pattern, and the same series cut into 11 classes
"""
from realbugs.kit import *


def create_dataset(dataset, labels, look_back=150):
    """Windows with one time step of 150 values, and the class of the value that follows."""
    starts = range(len(dataset) - look_back - 1)
    return np.stack([dataset[i:i + look_back] for i in starts])[:, None], np.stack([labels[i + look_back] for i in starts])


def program(fixed, run):
    rng = np.random.default_rng(0)
    values = np.tile(rng.random(24), 25) + rng.normal(0, 0.01, 600)
    dataset = ((values - values.min()) / (values.max() - values.min())).astype(np.float32)
    labels = one_hot(np.minimum(dataset * 11, 10), 11)
    cut = int(len(dataset) * 0.67)
    x, y = create_dataset(dataset[:cut], labels[:cut])
    xv, yv = create_dataset(dataset[cut:], labels[cut:])
    if not fixed:
        y = np.zeros_like(y)
    model = Sequential([
        Input(shape=(1, 150)),
        layers.LSTM(15),
        layers.Dense(22, activation="tanh"),
        layers.Dropout(0.2),
        layers.Dense(11, activation="softmax"),
    ])
    model.compile(loss="categorical_crossentropy", optimizer=keras.optimizers.Adam())
    run.fit(model, x, y, epochs=12, batch_size=1, probe=xv, score=lambda: accuracy(output(model, xv), yv))
