"""why my Tensorflow CNN's accuracy is zero while loss is not?

library  Keras, TensorFlow 2
symptom  accuracy is 0 and the loss stays near 10.3 in both epochs
kind     last activation
defect   a sigmoid output for the numbers of a regression, and only 2 epochs
fix      a linear output and more epochs, here 6
data     stand-in, 3,200 pairs of one-hot drugs and cells, and a target with a mean of 2.7
"""
from realbugs.kit import *


def pairs(rows):
    rng = np.random.default_rng(0)
    used = np.arange(139) < rng.integers(20, 61, (100, 1))
    drugs = np.eye(32, dtype=np.float32)[rng.integers(0, 32, (100, 139))] * used[:, :, None]
    cells = rng.random((200, 735, 2)) < 0.03
    drug, cell = rng.integers(0, 100, rows), rng.integers(0, 200, rows)
    target = 2.7 + rng.normal(0, 2.3, 100)[drug] + rng.normal(0, 1, 200)[cell] + rng.normal(0, 0.5, rows)
    return drugs[drug].astype(np.float32), cells[cell].astype(np.float32), target.astype(np.float32)


def program(fixed, run):
    drugs, cells, target = pairs(4000)
    input1 = layers.Input(shape=(139, 32))
    x1 = layers.Flatten()(input1)
    x2 = layers.Dense(64, activation="relu")(x1)
    x3 = layers.Dense(64, activation="relu")(x2)
    input2 = layers.Input(shape=(735, 2))
    y1 = layers.Flatten()(input2)
    y2 = layers.Dense(128, activation="relu")(y1)
    y3 = layers.Dense(64, activation="relu")(y2)
    merged = layers.concatenate([x3, y3], axis=-1)
    z = layers.Dense(64, activation="relu")(merged)
    out = layers.Dense(1, activation="linear" if fixed else "sigmoid")(z)
    model = Model(inputs=[input1, input2], outputs=out)
    model.compile(optimizer="sgd", loss="mean_squared_error")
    held = (drugs[3200:], cells[3200:])
    run.watch(model, held, lambda: minus_error(output(model, held), target[3200:]))
    for epoch in run.epochs(10):  # five recorded epochs hold one epoch of the post
        model.fit([drugs[:3200], cells[:3200]], target[:3200], epochs=3 if fixed else 1, verbose=0,
                  callbacks=[run.batches()])
