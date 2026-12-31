"""Getting Terrible Accuracy on CNN Model that I am Basing on a Research Paper: ~ 5%

library  Keras
symptom  the training and validation accuracy stay at about 0.05 for 46 classes
kind     last activation
defect   relu on the last layer with categorical_crossentropy
fix      a softmax on the last layer
data     stand-in, 2,000 drawn letters of 46 classes with the random moves of the post, and 1,500 steps
"""
from realbugs.kit import *


def letters(rng, shapes, count):
    """Images of 32x32 with three curved strokes, where each letter has a little noise in the points of the strokes."""
    y = rng.integers(0, 46, count)
    a, b, c = (shapes[y] + rng.normal(size=(count, 3, 3, 2))).transpose(2, 0, 1, 3)
    images = np.zeros((count, 32, 32), np.float32)
    for t in np.linspace(0, 1, 12):
        points = (1 - t) ** 2 * a + 2 * t * (1 - t) * b + t ** 2 * c
        near = np.exp(-(points[..., None] - np.arange(32)) ** 2 / 2)
        for stroke in range(3):
            images = np.maximum(images, near[:, stroke, 0, :, None] * near[:, stroke, 1, None, :])
    return images[..., None].astype(np.float32), y


def moved(x):
    """Random turns up to 50 degrees, shifts and zooms up to 20 percent and flips, as in the generator of the post.

    The shear of the post is below one degree and is left out.
    """
    n = len(x)
    angle = torch.empty(n).uniform_(-50, 50) * math.pi / 180
    zoom, flip = torch.empty(2, n).uniform_(0.8, 1.2), torch.randint(0, 2, (n,)) * 2 - 1
    shift = torch.empty(2, n).uniform_(-0.4, 0.4)  # the width of an image is 2 in these units
    cos, sin = angle.cos(), angle.sin()
    theta = torch.stack([cos * zoom[0] * flip, -sin * zoom[1], shift[0], sin * zoom[0] * flip, cos * zoom[1], shift[1]], 1)
    grid = F.affine_grid(theta.view(-1, 2, 3), (n, 1, 32, 32), align_corners=False)
    return F.grid_sample(torch.tensor(x)[..., 0][:, None], grid, align_corners=False)[:, 0, :, :, None].numpy()


def program(fixed, run):
    rng = np.random.default_rng(0)
    shapes = rng.uniform(5, 27, (46, 3, 3, 2))
    (x, y), (xv, yv) = letters(rng, shapes, 2000), letters(rng, shapes, 1000)
    model = Sequential([
        Input(shape=(32, 32, 1)),
        layers.Conv2D(filters=4, kernel_size=(5, 5), activation="relu", padding="valid"),
        layers.BatchNormalization(),
        layers.MaxPooling2D(pool_size=(2, 2), strides=(2, 2), padding="valid"),
        layers.Conv2D(filters=12, kernel_size=(5, 5), activation="relu", padding="valid"),
        layers.BatchNormalization(),
        layers.MaxPooling2D(pool_size=(2, 2), strides=(2, 2), padding="valid"),
        layers.Flatten(),
        layers.Dense(256, activation="relu"),
        layers.Dropout(0.5),
        layers.Dense(46, activation="softmax" if fixed else "relu"),
    ])
    opt = keras.optimizers.SGD(learning_rate=0.005, momentum=0.9)
    model.compile(optimizer=opt, loss="categorical_crossentropy")
    run.watch(model, xv, lambda: accuracy(output(model, xv), yv))
    for epoch in run.epochs(15):
        for _ in range(10):
            model.fit(moved(x), one_hot(y, 46), batch_size=200, verbose=0, callbacks=[run.batches()])
