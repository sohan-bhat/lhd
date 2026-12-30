"""Does my Keras multiple output NN not converge because i have not sufficient layers?

library  Keras
symptom  the model does not converge, and the mean squared error is in the area of 10^11
kind     loss
defect   categorical_crossentropy for a regression with three linear outputs
fix      the mean squared error as the loss
data     stand-in, 8,100 rows with 63 inputs and three outputs of about 300,000 with no nonlinear part
"""
from realbugs.kit import *


def program(fixed, run):
    rng = np.random.default_rng(0)
    x = rng.uniform(0, 100, (10800, 63))
    (x, y), (xv, yv) = split(x, x @ rng.uniform(0, 200, (63, 3)))
    visible = Input((63,))
    h = visible
    for units in (100, 100, 100, 70, 30):
        h = layers.Dense(units, activation="relu")(h)
    model = Model(visible, layers.Dense(3)(h))
    optimizer = keras.optimizers.Adam(learning_rate=0.001)
    model.compile(optimizer=optimizer, loss="mse" if fixed else "categorical_crossentropy")
    run.watch(model, xv, lambda: minus_error(output(model, xv), yv))
    for epoch in run.epochs(15):
        model.fit(x, y, epochs=5, batch_size=300, verbose=0, callbacks=[run.batches()])
