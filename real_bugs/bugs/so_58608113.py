"""Neural network isn't learning for a first few epochs on Keras

library  Keras
symptom  the accuracy stays at about 0.10 with a loss of 2.31 for the first 5 to 10 epochs
kind     hidden activation
defect   sigmoid units in all hidden layers, with nearly no gradient at both ends
fix      relu units in all hidden layers
data     same, MNIST with 2,500 rows, small turns and shifts, and 2,000 of the 20,000 steps
scale    all filters and units before the last layer divided by 4
"""
from realbugs.kit import *


def moved(x):
    """The images turned by at most 10 degrees and shifted by at most one pixel, as in the generator of the post."""
    angle = torch.empty(len(x)).uniform_(-10, 10) * math.pi / 180
    shift = torch.randint(-1, 2, (len(x), 2)) / 14
    turn = torch.stack([angle.cos(), -angle.sin(), shift[:, 0], angle.sin(), angle.cos(), shift[:, 1]], dim=1)
    grid = F.affine_grid(turn.view(-1, 2, 3), (len(x), 1, 28, 28), align_corners=False)
    return F.grid_sample(torch.tensor(x)[:, None], grid, padding_mode="border", align_corners=False)[:, 0, :, :, None].numpy()


def program(fixed, run):
    (x, y), (xv, yv) = images("mnist", 2500, 1000)
    # The file of the post already holds pixels from 0 to 1, and the generator divides by 255 once more.
    x, xv, y = x.astype(np.float32) / 255 / 255, xv[..., None].astype(np.float32) / 255 / 255, one_hot(y, 10)
    activation = "relu" if fixed else "sigmoid"
    model = Sequential([
        Input((28, 28, 1)),
        layers.Conv2D(16, (3, 3), padding="same", activation=activation),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(25, (3, 3), activation=activation),
        layers.MaxPooling2D((2, 2)),
        layers.Flatten(),
        layers.Dense(25, activation=activation),
        layers.Dense(10, activation="softmax"),
    ])
    model.compile(loss="categorical_crossentropy", optimizer="adam")
    run.watch(model, xv, lambda: accuracy(output(model, xv), yv))
    for epoch in run.epochs(20):
        for _ in range(2):
            model.fit(moved(x), y, batch_size=50, verbose=0, callbacks=[run.batches()])
