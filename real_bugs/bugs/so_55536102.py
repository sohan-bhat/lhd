"""Why is the accuracy always 0.00%with high loss on Keras for deep learning

library  Keras
symptom  the loss stays at 382.97 and the accuracy at 0 percent
kind     last activation
defect   a sigmoid output is at most 1, and the targets go from -600 to 254,000
fix      MinMaxScaler scales the targets to the range from 0 to 1, and StandardScaler scales the inputs
data     stand-in, 5,008 rows interpolated from the table of the post, and half of the rows are at rest
"""
from sklearn.preprocessing import StandardScaler

from realbugs.kit import *

TABLE = np.array([  # rows of the post with the first 2 inputs, the value of the other 4 inputs, and the output
    [2, 2, 2, 254040], [2, 2, -17.469, 250070], [2, 1.9997, -92.331, 234810], [2, 1.9936, -402.94, 171350],
    [2, 1.9724, -723.02, 105580], [2, 1.9373, -938.65, 60759], [1.9999, 1.8683, -1105.7, 24988],
    [1.9997, 1.7097, -1190.6, 3712], [1.9994, 1.6126, -1192.5, 898.37], [1.9944, 0.81985, -1100.6, -582.7],
    [1.9852, 0.13368, -1012.4, -592.21], [1.9695, -0.59677, -915.62, -600.78], [-0.49055, 2, 2, 0],
])


def system():
    place = np.minimum(np.random.default_rng(0).uniform(0, 24, 5008), 12)
    rows = np.column_stack([np.interp(place, np.arange(13), column) for column in TABLE.T])
    return split(rows[:, [0, 1, 2, 2, 2, 2]], rows[:, 3], 0.2)


def program(fixed, run):
    (x, y), (xv, yv) = system()
    low, high = 0, 1
    if fixed:
        scaler = StandardScaler().fit(x)
        x, xv = scaler.transform(x), scaler.transform(xv)
        low, high = y.min(), y.max()
    model = Sequential([
        Input((6,)),
        layers.Dense(64, kernel_initializer="uniform", activation="relu"),
        layers.Dense(32, activation="relu"),
        layers.Dense(16, activation="relu"),
        layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(optimizer="rmsprop", loss="mean_absolute_error")
    # 40 passes over the rows in each epoch, because one pass has only 2 steps
    x, y = np.tile(x, (40, 1)), np.tile((y - low) / (high - low), 40)
    run.fit(model, x, y, epochs=20, batch_size=2048, probe=xv,
            score=lambda: minus_error(output(model, xv) * (high - low) + low, yv))
