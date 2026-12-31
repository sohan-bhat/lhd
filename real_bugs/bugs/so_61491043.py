"""Image Recognition Model Guessing the Same Class Every Time

library  Keras, rebuilt in PyTorch
symptom  the model always guesses the largest class, or has an accuracy below 15 percent with class weights
kind     last activation
defect   the softmax comes before the average pooling over the image
fix      average pooling first and the softmax as the last step
data     stand-in, 1,280 generated skin photos with pixels from 0 to 1 and the class sizes of the post
scale    images of 64x64 in place of 600x450, and all filters before the last layer divided by 2
"""
from realbugs.kit import *

SIZES = (43, 66, 139, 14, 143, 856, 19)  # the class sizes of the post divided by 6.27
CLASS_WEIGHT = torch.tensor([2.99, 2.56, 1.82, 4.11, 1.79, 0.3, 3.8])


def conv(inputs, filters, size, **options):
    """A convolution with the start weights of Keras."""
    layer = nn.Conv2d(inputs, filters, size, **options)
    nn.init.xavier_uniform_(layer.weight)
    nn.init.zeros_(layer.bias)
    return layer


class Fire(nn.Module):
    """The fire module of SqueezeNet."""

    def __init__(self, inputs, squeeze, expand):
        super().__init__()
        self.squeeze = conv(inputs, squeeze, 1)
        self.expand1 = conv(squeeze, expand, 1)
        self.expand3 = conv(squeeze, expand, 3, padding=1)

    def forward(self, x):
        x = F.relu(self.squeeze(x))
        return torch.cat([F.relu(self.expand1(x)), F.relu(self.expand3(x))], dim=1)


class SqueezeNet(nn.Module):
    def __init__(self, fixed):
        super().__init__()
        self.fixed = fixed
        self.conv1 = conv(3, 32, 3, stride=2)
        self.pool = nn.MaxPool2d(3, stride=2)
        self.fire2, self.fire3 = Fire(32, 8, 32), Fire(64, 8, 32)
        self.fire4, self.fire5 = Fire(64, 16, 64), Fire(128, 16, 64)
        self.fire6, self.fire7 = Fire(128, 24, 96), Fire(192, 24, 96)
        self.fire8, self.fire9 = Fire(192, 32, 128), Fire(256, 32, 128)
        self.drop9 = nn.Dropout(0.5)
        self.conv10 = conv(256, 7, 1)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(self.fire3(self.fire2(x)))
        x = self.pool(self.fire5(self.fire4(x)))
        x = self.fire9(self.fire8(self.fire7(self.fire6(x))))
        x = self.conv10(self.drop9(x))
        if self.fixed:
            return keras.activations.softmax(x.mean(dim=(2, 3)))
        return torch.softmax(x, dim=1).mean(dim=(2, 3))


def photos(rng, sizes):
    """Skin with one lesion near the middle, where each class has a color and a size."""
    y = rng.permutation(np.repeat(np.arange(7), sizes))
    color = np.array([[0.75, 0.35, 0.3], [0.95, 0.55, 0.7], [0.6, 0.5, 0.2], [0.7, 0.6, 0.6],
                      [0.15, 0.1, 0.2], [0.45, 0.25, 0.15], [0.5, 0.05, 0.35]])
    size = np.array([0.5, 0.4, 0.6, 0.3, 0.6, 0.4, 0.3])
    skin, lesion = [base + rng.normal(0, 0.03, (len(y), 3)) for base in (np.array([0.9, 0.72, 0.62]), color[y])]
    row, column = np.mgrid[-1:1:64j, -1:1:64j]
    up, side = rng.uniform(-0.2, 0.2, (2, len(y), 1, 1))
    radius = (size[y] * rng.uniform(0.8, 1.2, len(y)))[:, None, None]
    inside = ((row - up) ** 2 + (column - side) ** 2 < radius ** 2)[:, None]
    x = np.where(inside, lesion[:, :, None, None], skin[:, :, None, None]) + rng.normal(0, 0.03, (len(y), 3, 64, 64))
    return x.clip(0, 1).astype(np.float32), y


def program(fixed, run):
    rng = np.random.default_rng(0)
    x, y = photos(rng, SIZES)
    xv, yv = photos(rng, [30] * 7)  # equal class sizes, so one guess for all photos has an accuracy of 0.143
    model = SqueezeNet(fixed)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, eps=1e-7)
    run.watch(model, xv, lambda: accuracy(output(model, xv), yv))
    for epoch in run.epochs(10):
        for xb, yb in minibatches(x, y, 32):
            optimizer.zero_grad()
            loss = keras.losses.categorical_crossentropy(F.one_hot(yb, 7).float(), model(xb))
            (loss * CLASS_WEIGHT[yb]).mean().backward()
            run.batch()
            optimizer.step()
