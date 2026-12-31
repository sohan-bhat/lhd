"""Poor quality classifier in Tflearn?

library  TFLearn, rebuilt in Keras
symptom  accuracy between 0.05 and 0.17 for 8 directions, and a loss near 6
kind     optimizer
defect   SGD with a learning rate of 0.1 on raw coordinates
fix      the default optimizer, which is Adam with a learning rate of 0.001
data     same, two points from 40 to 60, but 10,000 rows in batches of 1,000 instead of 100,000
"""
from realbugs.kit import *


def directions():
    rng = np.random.default_rng(0)
    points = rng.integers(40, 61, (400000, 4))
    step = np.sign(points[:, 2:] - points[:, :2])
    code = 3 * step[:, 0] + step[:, 1]
    rows = [np.where(code == k)[0][:1500] for k in (-4, -3, -2, -1, 1, 2, 3, 4)]
    return points[np.concatenate(rows)].astype(np.float32), np.repeat(np.arange(8), 1500)


def program(fixed, run):
    (x, y), (xv, yv) = split(*directions(), 1 / 6)
    start = [keras.initializers.TruncatedNormal(stddev=0.02) for _ in range(3)]
    model = Sequential([
        Input((4,)),
        layers.Dense(32, kernel_initializer=start[0]),
        layers.Dense(32, kernel_initializer=start[1]),
        layers.Dense(8, activation="softmax", kernel_initializer=start[2]),
    ])
    adam = keras.optimizers.Adam(learning_rate=0.001, epsilon=1e-8)
    model.compile(loss="categorical_crossentropy", optimizer=adam if fixed else keras.optimizers.SGD(learning_rate=0.1))
    run.watch(model, xv, lambda: accuracy(output(model, xv), yv))
    for epoch in run.epochs(15):
        model.fit(x, one_hot(y, 8), epochs=40, batch_size=1000, verbose=0, callbacks=[run.batches()])
