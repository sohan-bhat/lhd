"""Tensorflow: CNN training converges at a vector of zeros

library  TensorFlow 1, rebuilt in PyTorch
symptom  the output becomes a vector of zeros and the loss stays above 40,000
kind     last activation
defect   relu on the 48 outputs, so an output below 0 gives no gradient
fix      no activation on the outputs
data     stand-in, 2,000 generated depth images of a hand in millimeters with the x, y and z of 16 joints
scale    30x40 images instead of 240x320, and 4 filters and 512 units instead of 8 and 1024
"""
from realbugs.kit import *


def hands(rng, shape, count):
    """Images that hold the depth of the hand around each joint, and the joints in pixels and millimeters."""
    place = rng.uniform((100, 80, 250), (220, 160, 350), (count, 1, 3))
    joints = place + shape + rng.normal(0, 4, (count, 16, 3))
    cols, rows = np.meshgrid(np.arange(4, 320, 8), np.arange(4, 240, 8))
    near = np.zeros((count, 30, 40), bool)
    for x, y, _ in joints.transpose(1, 2, 0)[..., None, None]:
        near |= (x - cols) ** 2 + (y - rows) ** 2 < 20 ** 2
    images = np.where(near, place[:, :, 2:], 0)
    return torch.tensor(images[:, None]).float(), torch.tensor(joints.reshape(count, 48)).float()


class Net(nn.Module):
    def __init__(self, fixed):
        super().__init__()
        self.convolution_layer1 = nn.Conv2d(1, 4, 5, padding=2)
        self.fully_connected_layer1 = nn.Linear(15 * 20 * 4, 512)
        self.fully_connected_layer2 = nn.Linear(512, 48)
        self.last = nn.Identity() if fixed else nn.ReLU()
        for layer in (self.convolution_layer1, self.fully_connected_layer1, self.fully_connected_layer2):
            nn.init.trunc_normal_(layer.weight, std=0.1, a=-0.2, b=0.2)
            nn.init.constant_(layer.bias, 0.1)

    def forward(self, x):
        x = F.max_pool2d(torch.relu(self.convolution_layer1(x)), 2)
        x = torch.relu(self.fully_connected_layer1(x.flatten(1)))
        return self.last(self.fully_connected_layer2(x))


def program(fixed, run):
    rng = np.random.default_rng(0)
    shape = rng.uniform((-60, -50, -20), (60, 50, 20), (16, 3))
    (x, y), (xv, yv) = hands(rng, shape, 2000), hands(rng, shape, 300)
    net = Net(fixed)
    optimizer = torch.optim.Adam(net.parameters(), 1e-4)
    run.watch(net, xv, lambda: minus_error(output(net, xv), yv))
    for epoch in run.epochs(10):
        for _ in range(5):
            for xb, yb in minibatches(x, y, 100):
                loss = F.mse_loss(net(xb), yb)
                optimizer.zero_grad()
                loss.backward()
                run.batch()
                optimizer.step()
