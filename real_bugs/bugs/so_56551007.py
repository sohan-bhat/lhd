"""Loss won't decrease on Siamese Network

library  Keras
symptom  the loss stays between 0.666 and 0.6616 for 5 epochs, and the validation loss stays above 0.84
kind     input scale
defect   the first image of each pair is divided by 255 after both images were already cut to 0 and 1
fix      the division is removed
data     same, pairs of MNIST digits with 1,600 training pairs
scale    all filters and units divided by 2
"""
from realbugs.kit import *


def load_data(x, y, count, fixed):
    rng = np.random.default_rng(0)
    category = (np.arange(count) >= count // 2).astype(int)
    first = [rng.choice(np.flatnonzero(y == y[i])) for i in range(count)]
    second = [rng.choice(np.flatnonzero((y != y[i]) if category[i] else (y == y[i]))) for i in range(count)]
    a, b = [(x[rows] > 0.8).astype("float32").reshape(-1, 28, 28, 1) for rows in (first, second)]
    return a if fixed else a / 255, b, category


def program(fixed, run):
    (x, y), (xv, yv) = images("mnist", 10000, 2000)
    a, b, category = [part[:1600] for part in load_data(x, y, 2000, fixed)]  # validation_split=0.2
    av, bv, cv = load_data(xv, yv, 500, fixed)
    model = Sequential([
        Input((28, 28, 1)),
        layers.Conv2D(25, 5, activation="relu"),
        layers.MaxPooling2D(),
        layers.Conv2D(50, 3, activation="relu"),
        layers.MaxPooling2D(),
        layers.Conv2D(50, 3, activation="relu"),
        layers.Flatten(),
        layers.Dense(1024, activation="sigmoid"),
    ])
    input1, input2 = Input((28, 28, 1)), Input((28, 28, 1))
    distance = layers.Lambda(lambda t: keras.ops.abs(t[0] - t[1]))([model(input1), model(input2)])
    network = Model([input1, input2], layers.Dense(1, activation="sigmoid")(distance))
    network.compile(optimizer=keras.optimizers.Adam(learning_rate=0.0005), loss="binary_crossentropy")
    run.fit(network, [a, b], category, epochs=10, batch_size=32, probe=(av, bv),
            score=lambda: binary_accuracy(output(network, (av, bv)), cv))
