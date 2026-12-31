"""Keras fit() on ImageDataGenerator() with featurewise_center gives poor validation accuracy

library  Keras, rebuilt in PyTorch
symptom  validation accuracy is 1 percent, and 98.5 percent with no centering
kind     input scale
defect   the pixels are divided by 255 before the mean and the deviation of the raw pixels are applied
fix      no division by 255
data     same, 10,000 rows of MNIST with random shifts of up to 10 percent
scale    196 hidden units for 784
"""
from realbugs.kit import *


def shifted(x):
    """The random shifts of up to 10 percent of the image size."""
    move = (torch.rand(len(x), 2, 1) - 0.5) * 0.4
    grid = F.affine_grid(torch.cat([torch.eye(2).expand(len(x), 2, 2), move], 2), x.shape, align_corners=False)
    return F.grid_sample(x, grid, padding_mode="border", align_corners=False)


def program(fixed, run):
    (x, y), (xv, yv) = images("mnist", 10000, 2000)
    x, xv = [torch.tensor(a[:, None]).float() for a in (x, xv)]
    mean, std = x.mean(), x.std()
    rescale = 1 if fixed else 1 / 255
    x, xv = [(a * rescale - mean) / (std + 1e-6) for a in (x, xv)]
    net = nn.Sequential(nn.Flatten(), nn.Linear(784, 196), nn.ReLU(), nn.Linear(196, 10))
    for p in net.parameters():
        nn.init.normal_(p, std=0.05) if p.dim() > 1 else nn.init.zeros_(p)
    optimizer = torch.optim.Adam(net.parameters(), lr=0.001, eps=1e-7)
    xv = shifted(xv)  # the post also shifts the validation images
    run.watch(net, xv, lambda: accuracy(output(net, xv), yv))
    for epoch in run.epochs(20):
        for xb, yb in minibatches(x, y, 200):
            optimizer.zero_grad()
            p = keras.activations.softmax(net(shifted(xb)))
            loss = keras.losses.sparse_categorical_crossentropy(yb, p).mean()
            loss.backward()
            run.batch()
            optimizer.step()
