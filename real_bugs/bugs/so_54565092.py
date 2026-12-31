"""Keras - my model always returns accuracy "0" and loss "nan"

library  Keras
symptom  the loss is nan and the accuracy is 0 in all 50 epochs
kind     last activation
defect   no activation on the last layer with binary_crossentropy, so outputs leave the range from 0 to 1
fix      a sigmoid on the last layer
data     stand-in, 160 black images with the white outlines of trousers or bags, and two numbers per image
scale    88x88 images instead of 512x512
"""
from realbugs.kit import *


def outlines(x, y, count):
    """The outline of each object in three times the size, and the share of white pixels in both halves."""
    rows = np.flatnonzero(np.isin(y, (1, 8)))[:count]
    body = np.pad(x[rows].repeat(3, axis=1).repeat(3, axis=2) > 60, ((0, 0), (2, 2), (2, 2)))
    edge = (body != np.roll(body, 1, axis=1)) | (body != np.roll(body, 1, axis=2))
    features = np.stack([edge[:, :44].mean(axis=(1, 2)), edge[:, 44:].mean(axis=(1, 2))], axis=1)
    return edge[..., None].astype(np.float32) * 255, features.astype(np.float32), (y[rows] == 1).astype(np.float32)


def program(fixed, run):
    train, held_out = images("fashion_mnist", 2000, 2000)
    (x, features, y), (xv, fv, yv) = outlines(*train, 160), outlines(*held_out, 100)
    image_input = Input(shape=(88, 88, 1))
    aux_input = Input(shape=(2,))
    h = layers.Conv2D(32, (5, 5), activation="relu")(image_input)
    h = layers.Conv2D(24, (5, 5), activation="relu", strides=(2, 2))(h)
    h = layers.Conv2D(36, (5, 5), activation="relu", strides=(2, 2))(h)
    h = layers.Conv2D(48, (5, 5), activation="relu", strides=(2, 2))(h)
    h = layers.Conv2D(64, (5, 5), activation="relu")(h)
    h = layers.Conv2D(64, (3, 3), activation="relu")(h)
    h = layers.Dropout(0.5)(h)
    h = layers.Flatten()(h)
    h = layers.concatenate([h, aux_input])
    h = layers.Dense(100, activation="elu")(h)
    h = layers.Dense(50, activation="elu")(h)
    h = layers.Dense(10, activation="elu")(h)
    out = layers.Dense(1, activation="sigmoid" if fixed else None)(h)
    model = Model(inputs=[image_input, aux_input], outputs=[out])
    model.compile(loss="binary_crossentropy", optimizer="adam")
    run.fit(model, [x, features], y[:, None], epochs=10, batch_size=32, probe=(xv, fv),
            score=lambda: binary_accuracy(output(model, (xv, fv)), yv))
