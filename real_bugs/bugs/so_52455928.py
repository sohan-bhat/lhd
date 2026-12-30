"""keras loss is nan but accuracy well defined

library  Keras
symptom  the loss becomes nan after one or two steps with a batch size of 1
kind     last activation
defect   a relu on the last layer gives 0 for both classes, so categorical_crossentropy gives nan
fix      a sigmoid on the last layer
data     stand-in, 40 generated images with 14 channels and a cloud mask of 2 classes
scale    images of 32x32 for 512x512, and all filters divided by 8
"""
from scipy.ndimage import gaussian_filter

from realbugs.kit import *


def clouds(rng, gain, count):
    """Images where the clouds are brighter in all 14 channels, and the cloud mask."""
    field = gaussian_filter(rng.normal(size=(count, 32, 32)), (0, 3, 3))
    mask = field > np.quantile(field, 0.6)
    x = 0.2 + mask[..., None] * gain + rng.normal(size=(count, 32, 32, 14)) * 0.1
    return x.astype(np.float32), mask.astype(int)


def block(x, filters):
    x = layers.Conv2D(filters, 3, padding="same", activation="relu")(x)
    return layers.Conv2D(filters, 3, padding="same", activation="relu")(x)


def program(fixed, run):
    rng = np.random.default_rng(0)
    gain = rng.uniform(0.2, 0.6, 14)
    (x, y), (xv, yv) = clouds(rng, gain, 40), clouds(rng, gain, 40)
    inputs = Input((32, 32, 14))
    down = [block(inputs, 8)]
    for filters in (16, 32, 64, 128):
        down.append(block(layers.AveragePooling2D(2)(down[-1]), filters))
    up = down.pop()
    for filters in (64, 32, 16, 8):
        up = layers.Conv2DTranspose(filters, 3, strides=2, padding="same")(up)
        up = block(layers.concatenate([down.pop(), up]), filters)
    model = Model(inputs, layers.Conv2D(2, 3, padding="same", activation="sigmoid" if fixed else "relu")(up))
    optimizer = keras.optimizers.Adam(learning_rate=0.0001, global_clipnorm=0.5)
    model.compile(loss="categorical_crossentropy", optimizer=optimizer)
    run.fit(model, x, one_hot(y, 2).reshape(-1, 32, 32, 2), epochs=10, batch_size=1, probe=xv,
            score=lambda: accuracy(output(model, xv), yv))
