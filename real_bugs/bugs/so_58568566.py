"""optimizer.apply_gradients does not update the weights in TF 2.0

library  TensorFlow 2.0, rebuilt in PyTorch
symptom  the loss is 3.9185588 in every step
kind     start weights
defect   start weights from a normal distribution with a standard deviation of 1
fix      the start weights of glorot_uniform
data     same, one random image and one random target
scale    images of 64x64 for 128x128, and all filters divided by 4
"""
from realbugs.kit import *


def conv(a, b, up=False):
    return (nn.ConvTranspose2d if up else nn.Conv2d)(a, b, 3, padding=1, bias=False)


class UNet(nn.Module):
    def __init__(self):
        super().__init__()
        sizes = [4, 8, 16, 32, 64]
        self.down = nn.ModuleList(nn.ModuleList([conv(a, b), conv(b, b)]) for a, b in zip([3] + sizes, sizes))
        self.up = nn.ModuleList(nn.ModuleList([conv(3 * b, b, True), conv(b, b, True)]) for b in sizes[-2::-1])
        self.last = nn.Conv2d(4, 1, 1, bias=False)

    def forward(self, x):
        skips = []
        for i, pair in enumerate(self.down):
            x = F.max_pool2d(x, 2) if i else x
            for layer in pair:
                x = F.leaky_relu(layer(x), 0.2)
            skips.append(x)
        for pair, skip in zip(self.up, skips[-2::-1]):
            x = torch.cat([F.interpolate(x, scale_factor=2), skip], 1)
            for layer in pair:
                x = F.leaky_relu(layer(x), 0.2)
        return torch.sigmoid(self.last(x))


def program(fixed, run):
    rng = np.random.default_rng(0)
    image, target = [torch.tensor(rng.normal(size=(1, c, 64, 64))).float() for c in (3, 1)]
    model = UNet()
    for weights in model.parameters():
        nn.init.xavier_uniform_(weights) if fixed else nn.init.normal_(weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0001, eps=1e-7)

    def loss():  # the output is the first argument, as in the post
        return keras.losses.binary_crossentropy(model(image), target).mean()

    run.watch(model, image, lambda: -float(loss()))
    for epoch in run.epochs(15):
        for step in range(67):
            optimizer.zero_grad()
            loss().backward()
            run.batch()
            optimizer.step()
