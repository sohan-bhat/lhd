"""Why my training and validation loss is not changing?

library  Keras
symptom  a huge loss in the first epoch, and then 1896.7580 in every epoch
kind     input scale
defect   raw values and a learning rate of 0.01 for SGD, so the weights diverge and the relu units die
fix      standardized values, a linear output, and Adam with a learning rate of 0.0001
data     stand-in, 1,280 volumes with one raw bright spot and a mean square near 1,900
scale    volumes of 9x9x9 instead of 21x21x21, and all filters divided by 32
"""
from realbugs.kit import *


def volumes(rows):
    rng = np.random.default_rng(0)
    grid = np.stack(np.mgrid[:9, :9, :9])[None]
    middle = rng.uniform(2, 6, (rows, 3, 1, 1, 1))
    size, height = rng.uniform(1.5, 2.5, (rows, 1, 1, 1)), rng.uniform(60, 275, (rows, 1, 1, 1))
    spot = height * np.exp(-((grid - middle) ** 2).sum(axis=1) / (2 * size ** 2))
    return spot[..., None].astype(np.float32)


def program(fixed, run):
    raw = volumes(1280 + 256)
    mean, std = (raw[:1280].mean(), raw[:1280].std()) if fixed else (0, 1)
    x, xv = (raw[:1280] - mean) / std, (raw[1280:] - mean) / std
    conv = dict(kernel_size=(3, 3, 3), activation="relu", padding="same")
    inp = Input(shape=(9, 9, 9, 1))
    h = layers.Conv3D(16, **conv)(inp)
    h = layers.MaxPooling3D(pool_size=(3, 3, 3), padding="same")(h)
    h = layers.Conv3D(16, **conv)(h)
    h = layers.Conv3D(8, **conv)(h)
    encoded = layers.Conv3D(4, **conv)(h)
    h = layers.Conv3D(16, **conv)(encoded)
    h = layers.Conv3D(8, **conv)(h)
    h = layers.Conv3D(16, **conv)(h)
    h = layers.Conv3D(16, **conv)(h)
    h = layers.UpSampling3D((3, 3, 3))(h)
    decoded = layers.Conv3D(1, (3, 3, 3), activation="linear" if fixed else "relu", padding="same")(h)
    model = Model(inp, decoded)
    adam, sgd = keras.optimizers.Adam(learning_rate=0.0001), keras.optimizers.SGD(learning_rate=0.01)
    model.compile(optimizer=adam if fixed else sgd, loss="mse")
    run.watch(model, xv, lambda: minus_error(output(model, xv) * std + mean, raw[1280:]))
    for epoch in run.epochs(15):
        model.fit(x, x, epochs=2, batch_size=32, shuffle=True, verbose=0, callbacks=[run.batches()])
