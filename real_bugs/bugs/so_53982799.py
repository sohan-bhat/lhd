"""using keras to predict a binomial function

library  Keras
symptom  the prediction for 24 and for 40 is 2429427.8, where 49 and 81 are right
kind     input scale
defect   the input is not normalized
fix      the mean is subtracted from the input and the result is divided by the standard deviation
data     same, the ten training rows and the two test rows of the post
"""
from realbugs.kit import *


def program(fixed, run):
    x = np.arange(1, 11, dtype=np.float32).reshape(-1, 1)
    y = 2 * x[:, 0] + 1
    xv, yv = np.array([[24], [40]], dtype=np.float32), np.array([49, 81])
    if fixed:
        mean, std = x.mean(), x.std()
        x, xv = (x - mean) / std, (xv - mean) / std
    model = Sequential([
        Input((1,)),
        layers.Dense(200),
        layers.Activation("relu"),
        layers.Dense(45),
        layers.Activation("relu"),
        layers.Dense(1),
    ])
    model.compile(loss="mean_squared_error", optimizer="sgd")
    run.watch(model, x, lambda: minus_error(output(model, xv), yv))
    for epoch in run.epochs(20):
        model.fit(x, y, epochs=2, batch_size=50, verbose=0, callbacks=[run.batches()])
