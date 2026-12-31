"""Tensorflow custom loss function NaNs during training

library  Keras
symptom  the loss and all outputs are NaN after the first batch
kind     loss
defect   the loss still calculates with the NaN labels of images with no object
fix      zeros in place of the NaN labels before the loss is calculated
data     stand-in, 960 noisy images where half show one turned rectangle
scale    images of 64x64 instead of 200x200, and Adam with batches of 32, which the post does not show
"""
from realbugs.kit import *


def scenes(rng, count, size=64):
    """Images and labels with object_present, x, y, angle, width and height, where the last five are NaN with no object."""
    present = rng.random(count) < 0.5
    x, y = rng.uniform(16, 48, (2, count))
    angle, width, height = rng.uniform(0, math.pi, count), rng.uniform(8, 14, count), rng.uniform(16, 28, count)
    row, col = np.mgrid[:size, :size]
    right, down = col - x[:, None, None], row - y[:, None, None]
    cos, sin = np.cos(angle)[:, None, None], np.sin(angle)[:, None, None]
    across, along = abs(right * cos + down * sin), abs(down * cos - right * sin)
    inside = (across < width[:, None, None] / 2) & (along < height[:, None, None] / 2)
    pictures = rng.random((count, size, size)) + inside * present[:, None, None]
    labels = np.stack([present, x, y, angle, width, height], axis=1)
    labels[~present, 1:] = np.nan
    return pictures.astype(np.float32), labels.astype(np.float32)


def program(fixed, run):
    rng = np.random.default_rng(0)
    (x, y), (xv, yv) = scenes(rng, 960), scenes(rng, 400)
    binary_loss_func = keras.losses.BinaryCrossentropy()

    def loss_func(true_labels, pred_labels):
        binary_loss = binary_loss_func(true_labels[:, 0], pred_labels[:, 0])
        empty = torch.isnan(true_labels)
        if fixed:
            true_labels = torch.where(empty, torch.zeros_like(true_labels), true_labels)
            empty = true_labels == 0
            binary_loss = torch.where(empty, true_labels.mean(), binary_loss)
        zeros, difference = torch.zeros_like(true_labels), true_labels - pred_labels
        squares = torch.square(difference)
        mse_loss1 = torch.where(empty[:, 1:3], zeros[:, 1:3], squares[:, 1:3]).mean()
        mse_loss2 = torch.where(empty[:, 4:], zeros[:, 4:], squares[:, 4:]).mean()
        turn = torch.abs(torch.atan2(torch.sin(difference[:, 3]), torch.cos(difference[:, 3])))
        angular_loss = torch.where(empty[:, 3], zeros[:, 3], turn).mean()
        return mse_loss1 + mse_loss2 + binary_loss + angular_loss

    model = Sequential([Input(shape=(64, 64)), layers.Reshape((64, 64, 1))])
    for filters in (16, 32, 64):
        model.add(layers.Conv2D(filters, kernel_size=3, use_bias=False, padding="same"))
        model.add(layers.BatchNormalization())
        model.add(layers.Activation("relu"))
        model.add(layers.MaxPool2D())
    model.add(layers.Flatten())
    model.add(layers.Dense(6))
    model.compile(optimizer="adam", loss=loss_func)
    shown = yv[:, 0] == 1
    # The score is the error of the center for the images with an object.
    run.fit(model, x, y, epochs=12, batch_size=32, probe=xv,
            score=lambda: minus_error(output(model, xv)[shown, 1:3], yv[shown, 1:3]))
