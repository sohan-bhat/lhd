"""Unable to convert model from Keras to Tensorflow

library  TensorFlow 1, rebuilt in PyTorch
symptom  the output is 0.46732453 for all samples
kind     start weights
defect   start weights with a deviation of only 0.00001
fix      start weights with a deviation of 0.1
data     stand-in, 1,600 planes and cars from CIFAR-10 at 64x64, batches of 32, learning rate of 0.001
scale    all filters and units before the last layer divided by 4
"""
from realbugs.kit import *


class Net(nn.Module):
    def __init__(self, stddev):
        super().__init__()
        self.conv1, self.conv2 = nn.Conv2d(3, 16, 3), nn.Conv2d(16, 32, 3)
        self.conv3, self.conv4 = nn.Conv2d(32, 32, 3), nn.Conv2d(32, 16, 3)
        self.fc1, self.fc2, self.fc3 = nn.Linear(2 * 2 * 16, 128), nn.Linear(128, 64), nn.Linear(64, 1)
        for layer in self.children():
            nn.init.trunc_normal_(layer.weight, std=stddev, a=-2 * stddev, b=2 * stddev)
            nn.init.zeros_(layer.bias)

    def forward(self, x):
        x = F.max_pool2d(torch.relu(self.conv1(x)), 3, 2)
        x = F.max_pool2d(torch.relu(self.conv2(x)), 2, 2)
        x = F.max_pool2d(torch.relu(self.conv3(x)), 2, 2)
        x = F.max_pool2d(torch.relu(self.conv4(x)), 2, 2).flatten(1)
        x = torch.relu(self.fc2(torch.relu(self.fc1(x))))
        return torch.sigmoid(self.fc3(x))


def two_classes(x, y):
    keep = y[:, 0] < 2
    x = x[keep].transpose(0, 3, 1, 2).repeat(2, axis=2).repeat(2, axis=3)
    return x.astype(np.float32) / 255, y[keep].astype(np.float32)


def program(fixed, run):
    (x, y), (xv, yv) = (two_classes(*part) for part in images("cifar10", 10000, 2500))
    x, y = x[:1600], y[:1600]
    net = Net(0.1 if fixed else 0.00001)
    optimizer = torch.optim.Adam(net.parameters(), lr=0.001)
    run.watch(net, xv, lambda: binary_accuracy(output(net, xv), yv))
    for epoch in run.epochs(10):
        for xb, yb in minibatches(x, y, 32):
            p = net(xb)
            loss = -(yb * torch.log(p + 1e-7) + (1 - yb) * torch.log(1 - p + 1e-7)).mean()
            optimizer.zero_grad()
            loss.backward()
            run.batch()
            optimizer.step()
