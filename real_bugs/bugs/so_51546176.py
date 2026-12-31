"""Different behaviour between same implementations of TensorFlow and Keras

library  TensorFlow 1.9, rebuilt in Keras
symptom  the loss of the TensorFlow program does not decrease in 30 epochs, and the Keras program learns well
kind     batch or epochs
defect   every step gets all training rows, so 30 epochs have only 30 updates
fix      batches of 4 rows, as in the Keras program of the post
data     stand-in, 100 images of 64x64 with a bright square, 4 more input numbers and 4 target numbers
"""
from realbugs.kit import *


def toy(rng, count):
    """The targets depend on the place of the square and on the four numbers."""
    pictures = rng.random((count, 64, 64, 3)) * 0.2
    corners = rng.integers(0, 53, (count, 2))
    for picture, (row, column) in zip(pictures, corners):
        picture[row:row + 12, column:column + 12] = 1
    row, column = corners.T / 26 - 1
    vectors = rng.uniform(-1, 1, (count, 4))
    turn = np.array([[1, 0.5, 0, -0.5], [0, 1, 0.5, 0.5], [-0.5, 0, 1, 0.5], [0.5, -0.5, 0.5, 1]])
    label = 3 * (vectors @ turn + np.stack([row, column, row - column, row + column], 1) / 2)
    return (pictures.astype(np.float32), vectors.astype(np.float32)), label.astype(np.float32)


def program(fixed, run):
    rng = np.random.default_rng(0)
    (x, label), (xv, labelv) = toy(rng, 100), toy(rng, 100)
    input1 = Input(shape=(64, 64, 3))
    input2 = Input(shape=(4,))
    x1 = layers.Conv2D(filters=30, kernel_size=5, strides=(2, 2), padding="valid", activation="relu")(input1)
    x1 = layers.Conv2D(filters=30, kernel_size=5, strides=(2, 2), padding="valid", activation="relu")(x1)
    x1 = layers.Dense(units=30)(layers.Flatten()(x1))
    x2 = layers.Dense(units=30, activation="relu")(input2)
    x3 = layers.Dense(units=30)(layers.concatenate([x1, x2]))
    model = Model(inputs=[input1, input2], outputs=layers.Dense(units=4)(x3))
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=0.001, epsilon=1e-8), loss="mse")
    run.watch(model, xv, lambda: minus_error(output(model, xv), labelv))
    for epoch in run.epochs(15):
        model.fit(list(x), label, batch_size=4 if fixed else 100, epochs=2, verbose=0, callbacks=[run.batches()])
