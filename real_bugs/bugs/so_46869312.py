"""inconsistent results between Keras and MLPClassifier sklearn

library  Keras
symptom  the loss falls to minus 0.77 and the accuracy stays near 0, where MLPClassifier reaches 99 percent
kind     labels
defect   classes 1 and minus 1 for a sigmoid output, which ends at 0 and 1
fix      classes 1 and 0, and start weights from glorot_uniform
data     stand-in, 10,000 rows of 64 random signs, where the class is the XOR of two weighted votes
"""
from realbugs.kit import *


def responses(count):
    """64 signs per row, and the product of the signs of two weighted sums over 32 of the columns."""
    rng = np.random.default_rng(0)
    x = rng.choice([-1, 1], (count, 64)).astype(np.float32)
    votes = x[:, :32] @ rng.normal(size=(32, 2))
    return x, np.sign(votes[:, 0] * votes[:, 1]).astype(np.float32)


def program(fixed, run):
    (x, y), (xv, yv) = split(*responses(12500), 0.2)
    if fixed:
        y = (y + 1) / 2
    num_stages, hidden_units = 64, 64

    def start(inputs, units):
        bound = np.sqrt(3.5 / (inputs + 1 + units))
        return "glorot_uniform" if fixed else keras.initializers.RandomUniform(minval=-bound, maxval=bound)

    model = Sequential([
        Input((num_stages,)),
        layers.Dense(num_stages, activation="relu", kernel_initializer=start(num_stages, num_stages)),
        layers.Dense(hidden_units, activation="relu", kernel_initializer=start(num_stages, hidden_units)),
        layers.Dense(1, activation="sigmoid", kernel_initializer=start(hidden_units, 0)),
    ])
    model.compile(loss="binary_crossentropy", optimizer=keras.optimizers.Adam(learning_rate=1e-3))
    x, y = np.tile(x, (3, 1)), np.tile(y[:, None], (3, 1))  # three passes in every recorded epoch
    run.fit(model, x, y, epochs=15, batch_size=200, probe=xv, score=lambda: binary_accuracy(output(model, xv), yv))
