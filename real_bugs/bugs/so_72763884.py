"""Why is my autoencoder not learning the FMNIST dataset?

library  PyTorch
symptom  after 1,000 steps the output does not look like the input image
kind     loss
defect   the binary cross-entropy as the loss for images, with all images in every step
fix      the mean squared error, batches of 32 images and a learning rate of 0.01 instead of 0.001
data     same, 1,280 images of Fashion-MNIST, with 1,000 steps for the bug and 28,800 steps for the fix
scale    14x14 images instead of 28x28, and 128 units instead of 512 in the two large layers
"""
from realbugs.kit import *


def program(fixed, run):
    (x, _), (xv, _) = images("fashion_mnist", 1280, 500)
    x, xv = (F.avg_pool2d(torch.tensor(part)[:, None] / 255, 2) for part in (x, xv))
    model = nn.Sequential(
        nn.Flatten(),
        nn.Linear(14 * 14, 128), nn.ReLU(),
        nn.Linear(128, 30), nn.ReLU(),
        nn.Linear(30, 128), nn.ReLU(),
        nn.Linear(128, 14 * 14), nn.Sigmoid(),
    )
    loss_fn = nn.MSELoss() if fixed else nn.BCELoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=1e-2 if fixed else 1e-3)
    run.watch(model, xv, lambda: minus_error(output(model, xv), xv.flatten(1)))
    for epoch in run.epochs(20):
        # The post has 1,000 steps with all images, and the answer has 50 passes over 60,000 images.
        for _ in range(36 if fixed else 50):
            for xb, yb in minibatches(x, x.flatten(1), 32 if fixed else 1280):
                optimizer.zero_grad()
                loss = loss_fn(model(xb), yb)
                loss.backward()
                run.batch()
                optimizer.step()
