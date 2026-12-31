"""Training a model with tensorflow,but loss just won't go down?

library  TensorFlow 1, rebuilt in PyTorch
symptom  the loss drops in the first few batches and then never goes down
kind     input scale
defect   raw pixels of 0 and 255
fix      the pixels are divided by 255
data     stand-in, 62 invented characters of four black strokes on white, 1,984 images of 32x32
scale    8, 16, 32 and 64 filters instead of 32, 64, 128 and 256
"""
from realbugs.kit import *


class Net(nn.Module):
    """The dropout of the post does nothing, because tf.layers.dropout is off without training=True."""

    def __init__(self):
        super().__init__()
        self.convs = nn.ModuleList(nn.Conv2d(a, b, 3, padding=1) for a, b in ((1, 8), (8, 16), (16, 32), (32, 64)))
        self.last = nn.Conv2d(64, 62, 2)
        for layer in (*self.convs, self.last):
            std = (2 / layer.weight[0].numel()) ** 0.5 / 0.8796
            nn.init.trunc_normal_(layer.weight, std=std, a=-2 * std, b=2 * std)
            nn.init.zeros_(layer.bias)

    def forward(self, x):
        for conv in self.convs:
            x = F.max_pool2d(torch.relu(conv(x)), 2)
        return torch.softmax(self.last(x).flatten(1), dim=1)


def characters(rng, shapes, labels):
    """Each class is one line through five points, with small moves of the points in every image."""
    points = shapes[labels] + rng.normal(0, 0.7, (len(labels), 5, 2)) + rng.uniform(-2, 2, (len(labels), 1, 2))
    grid = np.stack(np.meshgrid(np.arange(32), np.arange(32)), axis=-1).reshape(-1, 2)
    x = np.full((len(labels), 1024), 255, np.float32)
    for i in range(4):
        a, way = points[:, i, None], points[:, i + 1, None] - points[:, i, None]
        along = np.clip(((grid - a) * way).sum(-1) / (way ** 2).sum(-1), 0, 1)
        x[np.linalg.norm(grid - a - along[..., None] * way, axis=-1) < 1.5] = 0
    return x.reshape(-1, 1, 32, 32)


def program(fixed, run):
    rng = np.random.default_rng(0)
    shapes = rng.uniform(5, 27, (62, 5, 2))
    y, yv = np.arange(1984) % 62, np.arange(620) % 62
    x, xv = characters(rng, shapes, y), characters(rng, shapes, yv)
    if fixed:
        x, xv = x / 255, xv / 255
    net = Net()
    optimizer = torch.optim.Adam(net.parameters(), lr=0.001)
    run.watch(net, xv, lambda: accuracy(output(net, xv), yv))
    for epoch in run.epochs(15):
        for xb, yb in minibatches(x, y, 32):
            label = F.one_hot(yb, 62)
            clip = net(xb).clamp(1e-7, 1 - 1e-7)
            loss = (-label * torch.log(clip) - (1 - label) * torch.log(1 - clip)).sum(dim=-1).mean()
            optimizer.zero_grad()
            loss.backward()
            run.batch()
            optimizer.step()
