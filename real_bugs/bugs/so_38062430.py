"""Training a simple net doesn't appear to change values of variables more than once

library  TensorFlow before 1.0, rebuilt in PyTorch
symptom  the weights change in the first step and then never again
kind     loss
defect   the loss is the sum of the errors of all pixels in all images of the batch
fix      the mean over the images of the summed errors, and Adam in place of gradient descent
data     same, 20 pairs of random images from the generator of the post, with 1,500 steps
scale    images of 32x32 instead of 128x128, and all filters before the last layer divided by 4
"""
from realbugs.kit import *


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, 7)
        self.conv2 = nn.Conv2d(16, 8, 5)
        self.conv3 = nn.Conv2d(8, 1, 3)
        for layer in self.children():
            nn.init.normal_(layer.weight)
            nn.init.constant_(layer.bias, 0.1)

    def forward(self, x1):
        x2 = F.elu(self.conv1(x1))
        x3 = F.elu(self.conv2(x2))
        return F.elu(self.conv3(x3))


def pairs(rng, count):
    return [torch.tensor(rng.random((count, 1, size, size))).float() for size in (32, 32 - 12)]


def program(fixed, run):
    rng = np.random.default_rng(0)
    (in_images, out_images), (xv, yv) = pairs(rng, 20), pairs(rng, 50)
    model = Net()
    optimizer = (torch.optim.Adam if fixed else torch.optim.SGD)(model.parameters(), lr=0.001)
    torch.set_flush_denormal(True)  # gradients below 1e-38 count as 0, because such numbers make a step ten times slower
    run.watch(model, xv, lambda: minus_error(output(model, xv), yv))
    for epoch in run.epochs(15):
        for _ in range(100):
            optimizer.zero_grad()
            diff_image = (model(in_images) - out_images).abs()
            loss = diff_image.sum(dim=(1, 2, 3)).mean() if fixed else diff_image.sum()
            loss.backward()
            run.batch()
            optimizer.step()
    torch.set_flush_denormal(False)
