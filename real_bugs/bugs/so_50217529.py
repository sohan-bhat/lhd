"""the huge difference of two different implementation for the same model

library  Keras
symptom  the loss stops at 0.0647 after one epoch, and the mean absolute error is the same number
kind     last activation
defect   a relu on the single output, which can become zero for every row
fix      a linear output
data     stand-in, 2,560 series of 64 values, where 6.5 percent hold a pulse and have the target 1
scale    all filters and hidden units divided by 4
"""
from realbugs.kit import *


def program(fixed, run):
    rng = np.random.default_rng(0)
    y = (np.arange(3200) % 200 < 13).astype(np.float32)
    middle = rng.uniform(8, 56, (3200, 1))
    pulse = 2 * np.exp(-((np.arange(64) - middle) / 3) ** 2 / 2)
    x = (rng.normal(0, 0.3, (3200, 64)) + y[:, None] * pulse)[:, :, None]
    (x, y), (xv, yv) = split(x, y, 0.2)
    model = Sequential([
        Input((64, 1)),
        layers.Conv1D(15, 32, strides=1, activation="relu", padding="causal"),
        layers.Conv1D(20, 10, strides=1, activation="relu", padding="causal"),
        layers.Conv1D(25, 5, strides=1, activation="relu", padding="causal"),
        layers.MaxPooling1D(2),
        layers.Dense(75, activation="relu"),
        layers.Flatten(),
        layers.Dense(1, activation="linear" if fixed else "relu"),
    ])
    # the Adagrad of old Keras has a rate of 0.01, starts at 0 and adds 1e-7 after the square root
    optimizer = keras.optimizers.Adagrad(learning_rate=0.01, initial_accumulator_value=0.0, epsilon=1e-14)
    model.compile(loss="mean_squared_error", optimizer=optimizer)
    run.watch(model, xv, lambda: minus_error(output(model, xv), yv))
    for epoch in run.epochs(15):
        model.fit(x, y, epochs=4, batch_size=256, shuffle=True, verbose=0, callbacks=[run.batches()])
