"""Neural network blind guessing

library  TensorFlow before 1.0, rebuilt in PyTorch
symptom  the network stops learning at an accuracy of 0.5, which is worse than before the training
kind     input scale
defect   raw pixels from 0 to 255 go into the network
fix      pixels scaled to the range from minus 1 to 1, and RGB images, which both versions here already have
data     stand-in, 600 generated images in one batch, half with a blue ball on grass and half with only grass
scale    images of 50x50 for 100x100, and a pooling of 13x13 for 25x25
"""
from realbugs.kit import *


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 8, 5, stride=2)
        self.fc1 = nn.Linear(2 * 2 * 8, 2)
        for layer in (self.conv1, self.fc1):
            nn.init.trunc_normal_(layer.weight, std=0.3, a=-0.6, b=0.6)
            nn.init.constant_(layer.bias, 0.2)

    def forward(self, x):
        h_conv1 = F.relu(self.conv1(F.pad(x, (1, 2, 1, 2))))
        h_pool1 = F.max_pool2d(F.pad(h_conv1, (0, 1, 0, 1)), 13)
        return torch.softmax(self.fc1(h_pool1.flatten(1)), dim=1)


def photos(rng, count):
    """Green grass with a rough texture, and a large blue ball in the second half of the images."""
    y = np.repeat([0, 1], count // 2)
    x = np.array([70, 130, 50])[:, None, None] + rng.normal(0, 25, (count, 1, 50, 50))
    x = x + rng.normal(0, 8, (count, 3, 50, 50))
    place = np.arange(50)
    for picture in x[count // 2:]:
        row, column, radius = rng.uniform(15, 35), rng.uniform(15, 35), rng.uniform(9, 16)
        ball = (place[:, None] - row) ** 2 + (place - column) ** 2 < radius ** 2
        picture[:, ball] = np.array([40, 70, 200])[:, None] + rng.normal(0, 10, (3, ball.sum()))
    return x.clip(0, 255).astype(np.float32), y


def program(fixed, run):
    rng = np.random.default_rng(0)
    (x, y), (xv, yv) = photos(rng, 600), photos(rng, 200)
    if fixed:
        x, xv = (x / 255 - 0.5) * 2, (xv / 255 - 0.5) * 2
    x, y_ = torch.tensor(x), torch.tensor(one_hot(y, 2))
    model = Net()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.001)
    run.watch(model, xv, lambda: accuracy(output(model, xv), yv))
    for epoch in run.epochs(15):
        for _ in range(20):
            optimizer.zero_grad()
            cross_entropy = -(y_ * torch.log(model(x))).sum(dim=1).mean()
            cross_entropy.backward()
            run.batch()
            optimizer.step()
