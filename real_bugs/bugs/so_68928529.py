"""Pytorch ConvNet loss remains unchanged and only one class is predicted

library  PyTorch
symptom  the loss stays at 0.693147, and all 4,866 test images get class 0, which is right for 65 percent
kind     last activation
defect   a ReLU after the last linear layer
fix      no ReLU after the last linear layer
data     stand-in, 1,840 T-shirts and pullovers of Fashion-MNIST as 16 bit images, and 435 steps for 431
"""
from realbugs.kit import *


def two_classes(x, y, count):
    """T-shirts as class 0 and pullovers as class 1, in the 65 to 35 split of the post."""
    rows = np.concatenate([np.flatnonzero(y == 0)[:count * 65 // 100], np.flatnonzero(y == 2)[:count * 35 // 100]])
    # The first loss of 3,786 in the post needs pixels in the ten thousands, as in raw 16 bit images.
    return x[rows].astype(np.float32) * 257, (y[rows] == 2).astype(int)


def program(fixed, run):
    train, held_out = images("fashion_mnist", 15000, 8000)
    (x, y), (xv, yv) = two_classes(*train, 1840), two_classes(*held_out, 1000)
    net = nn.Sequential(
        nn.Flatten(),
        nn.Linear(784, 512), nn.ReLU(),
        nn.Linear(512, 512), nn.ReLU(),
        nn.Linear(512, 2), nn.Identity() if fixed else nn.ReLU(),
    )
    class_weights = torch.tensor([0.3481, 0.6519])
    optimizer = torch.optim.Adam(net.parameters(), lr=0.0001)
    run.watch(net, xv, lambda: accuracy(output(net, xv), yv))
    for epoch in run.epochs(15):
        for xb, yb in minibatches(x, y, 64):
            optimizer.zero_grad()
            loss = F.cross_entropy(net(xb), yb, weight=class_weights)
            loss.backward()
            run.batch()
            optimizer.step()
