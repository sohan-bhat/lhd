"""Model not training and negative loss when whitening input data

library  Keras, rebuilt in PyTorch
symptom  the loss is negative at minus 2.56, and the network does not train
kind     labels
defect   the masks are normalized too, so the targets leave the range from 0 to 1 of the sigmoid
fix      no featurewise_center and no featurewise_std_normalization
data     stand-in, 160 generated images with 3 channels and a mask of one object
scale    images of 32x32 for 128x128, and all filters divided by 4
"""
from realbugs.kit import *


def conv(a, b, up=False):
    layer = nn.ConvTranspose2d(a, b, 3, 2, padding=1, output_padding=1) if up else nn.Conv2d(a, b, 3, padding=1)
    nn.init.xavier_uniform_(layer.weight)
    nn.init.zeros_(layer.bias)
    return nn.Sequential(layer, nn.BatchNorm2d(b, eps=0.001, momentum=0.01), nn.ReLU())


class UNet(nn.Module):
    def __init__(self):
        super().__init__()
        sizes = [4, 8, 16, 32, 64]
        self.down = nn.ModuleList(nn.Sequential(conv(a, b), conv(b, b)) for a, b in zip([3] + sizes, sizes))
        self.up = nn.ModuleList(conv(2 * b, b, up=True) for b in sizes[-2::-1])
        self.join = nn.ModuleList(nn.Sequential(conv(2 * b, b), conv(b, b)) for b in sizes[-2::-1])
        self.last = nn.Conv2d(4, 1, 1)
        nn.init.xavier_uniform_(self.last.weight)
        nn.init.zeros_(self.last.bias)

    def forward(self, x):
        skips = []
        for i, part in enumerate(self.down):
            x = part(F.max_pool2d(x, 2) if i else x)
            skips.append(x)
        for up, join, skip in zip(self.up, self.join, skips[-2::-1]):
            x = join(torch.cat([up(x), skip], 1))
        return torch.sigmoid(self.last(x))


def scenes(rng, count):
    """Raw pixels with one bright disc on a darker ground, and the mask of the disc."""
    row, col = np.mgrid[:32, :32]
    (a, b), radius = rng.uniform(10, 22, (2, count, 1, 1)), rng.uniform(6, 11, (count, 1, 1))
    mask = ((row - a) ** 2 + (col - b) ** 2 < radius ** 2)[:, None]
    light = rng.uniform(40, 120, (count, 3, 1, 1)) + mask * rng.uniform(40, 110, (count, 3, 1, 1))
    pixels = (light + rng.normal(0, 20, (count, 3, 32, 32))).clip(0, 255)
    return torch.tensor(pixels).float(), torch.tensor(mask).float()


def augment(x):
    """A random rotation, shift, zoom and flip, the same for an image and the mask."""
    n = len(x)
    angle, zoom = (torch.rand(n) - 0.5) * math.pi / 3, 0.8 + 0.4 * torch.rand(n)
    flip, move = torch.randint(0, 2, (n,)) * 2 - 1, (torch.rand(2, n) - 0.5) * 0.8
    cos, sin = torch.cos(angle) * zoom, torch.sin(angle) * zoom
    theta = torch.stack([torch.stack([cos * flip, -sin, move[0]], 1), torch.stack([sin * flip, cos, move[1]], 1)], 1)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    return F.grid_sample(x, grid, padding_mode="border", align_corners=False)


def program(fixed, run):
    rng = np.random.default_rng(0)
    (x, y), (xv, yv) = scenes(rng, 160), scenes(rng, 64)
    both = torch.cat([x, y], 1)
    mean, std = torch.zeros(1, 4, 1, 1), torch.ones(1, 4, 1, 1)
    if not fixed:
        moved = augment(torch.cat([both, both]))
        mean, std = moved.mean((0, 2, 3), keepdim=True), moved.std((0, 2, 3), keepdim=True)
    model = UNet()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, eps=1e-7)
    # the post normalizes the training images and masks, and gives the validation images as raw pixels
    run.watch(model, (xv - mean[:, :3]) / std[:, :3], lambda: binary_accuracy(output(model, xv), yv))
    for epoch in run.epochs(12):
        for _ in range(2):
            for rows in torch.randperm(len(both)).split(16):
                batch = (augment(both[rows]) - mean) / std
                optimizer.zero_grad()
                out, target = model(batch[:, :3]).clamp(1e-7, 1 - 1e-7), batch[:, 3:]
                loss = -(target * torch.log(out) + (1 - target) * torch.log(1 - out)).mean()
                loss.backward()
                run.batch()
                optimizer.step()
