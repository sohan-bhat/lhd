"""simple keras nn does not predict well

library  Keras
symptom  all predictions are almost the same and not close to the real values
kind     input scale
defect   inputs and targets divided by 100 are very small, and 500 epochs with a sigmoid output are too few
fix      inputs with another scaling, raw targets with a linear output, and 5,000 epochs with batches of 5
data     same, the five rows of the post
"""
from realbugs.kit import *


def program(fixed, run):
    x = np.array([[1, 10], [7, 4], [8, 7], [1, 15], [4, 4]], dtype=np.float32)
    y = np.array([4, 8, 7, 5, 1], dtype=np.float32)
    inputs, targets = ((x - x.std()) / x.mean(), y) if fixed else (x / 100, y / 100)
    model = Sequential([
        Input(shape=(2,)),
        layers.Dense(4, activation="sigmoid", kernel_initializer="random_uniform"),
        layers.Dense(2, activation="sigmoid", kernel_initializer="random_uniform"),
        layers.Dense(1, activation="linear" if fixed else "sigmoid", kernel_initializer="random_uniform"),
    ])
    model.compile(loss="mean_squared_error", optimizer="adam")
    # The post and the answer compare the predictions for the five training rows with the real values.
    run.watch(model, inputs, lambda: minus_error(output(model, inputs) * (1 if fixed else 100), y))
    for epoch in run.epochs(10):
        if fixed:
            for step in range(500):  # one step with all five rows is one epoch
                model.train_on_batch(inputs, targets)
                run.batch()
        else:
            model.fit(inputs, targets, epochs=50, batch_size=3, verbose=0, callbacks=[run.batches()])
