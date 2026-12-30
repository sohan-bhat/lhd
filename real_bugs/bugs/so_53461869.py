"""Pytorch: "Model Weights not Changing"

library  PyTorch
symptom  the weights of the first layer are the same before and after a training step
kind     hidden activation
defect   relu units are dead from the start, because the volumes are in Hounsfield units
fix      leaky_relu in place of every relu
data     stand-in, 64 generated scans of a body in Hounsfield units and the mask of one organ
scale    volumes of 48x48x48 in place of 64x64x64, and batches of 8 in place of 32
"""
from realbugs.kit import *


class Unet(nn.Module):
    def __init__(self, fixed):
        super().__init__()
        self.act = F.leaky_relu if fixed else F.relu
        self.conv1 = nn.Conv3d(1, 2, kernel_size=3)
        self.conv2 = nn.Conv3d(2, 2, kernel_size=3)
        self.conv3 = nn.Conv3d(2, 4, kernel_size=3)
        self.conv4 = nn.Conv3d(4, 4, kernel_size=3)
        self.convbottom1 = nn.Conv3d(4, 8, kernel_size=3)
        self.convbottom2 = nn.Conv3d(8, 8, kernel_size=3)
        self.upConv0 = nn.Conv3d(8, 4, kernel_size=3)
        self.upConv1 = nn.Conv3d(4, 4, kernel_size=3)
        self.upConv2 = nn.Conv3d(4, 2, kernel_size=3)
        self.upConv3 = nn.Conv3d(2, 2, kernel_size=3)
        self.upConv4 = nn.Conv3d(2, 1, kernel_size=1)
        self.mp = nn.MaxPool3d(kernel_size=3, stride=2, padding=1)

    def forward(self, x):
        x = self.act(self.conv2(self.act(self.conv1(x))))
        x = self.act(self.conv4(self.act(self.conv3(self.mp(x)))))
        x = self.act(self.convbottom2(self.act(self.convbottom1(self.mp(x)))))
        x = F.interpolate(x, scale_factor=2, mode="trilinear")
        x = self.act(self.upConv1(self.act(self.upConv0(x))))
        x = F.interpolate(x, scale_factor=2, mode="trilinear")
        x = self.act(self.upConv3(self.act(self.upConv2(x))))
        return self.act(self.upConv4(x))


def scans(count=80):
    rng = np.random.default_rng(0)

    def ball(center, radius):
        d = (np.arange(48, dtype=np.float32) - center[..., None]) ** 2
        return d[:, 0, :, None, None] + d[:, 1, None, :, None] + d[:, 2, None, None, :] < radius.reshape(-1, 1, 1, 1) ** 2

    body = ball(rng.uniform(22, 25, (count, 3)), rng.uniform(19, 22, count))
    organ = ball(rng.uniform(18, 29, (count, 3)), rng.uniform(4, 8, count))
    x = np.where(body, 40, -1000) + 260 * organ + rng.normal(0, 15, body.shape)
    return x[:, None], organ[:, None, 20:28, 20:28, 20:28].astype(np.float32)


def program(fixed, run):
    (x, y), (xv, yv) = split(*scans(), 0.2)
    unet = Unet(fixed)
    optimizer = torch.optim.Adam(unet.parameters(), lr=0.001)
    run.watch(unet, xv, lambda: minus_error(output(unet, xv), yv))
    for epoch in run.epochs(15):
        for xb, yb in minibatches(x, y, 8):
            optimizer.zero_grad()
            loss = F.mse_loss(unet(xb), yb)
            loss.backward()
            run.batch()
            optimizer.step()
