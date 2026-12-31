"""Why is my loss not decreasing over training 10 epochs?

library  PyTorch
symptom  the loss of an epoch stays near 38 for 9 epochs, and the accuracy is 0.49
kind     learning rate
defect   a learning rate of 0.1 for Adam is too high
fix      a learning rate of 0.001, and at least 25 epochs, here 30 for both versions
data     stand-in, 432 gray images of two CIFAR-10 classes with random flips, in batches of 8
scale    images of 32x32 for 224x224, and all filters before the last layer divided by 2
"""
from realbugs.kit import *


class RONANet(nn.Module):
    def __init__(self):
        super().__init__()
        self.relu = nn.ReLU()
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.classifier = nn.Sequential(nn.Conv2d(128, 1, kernel_size=1, stride=1))
        self.conv_layers = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, stride=1, padding=1), nn.BatchNorm2d(16), self.relu, self.maxpool,
            nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=1), nn.BatchNorm2d(32), self.relu, self.maxpool,
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1), nn.BatchNorm2d(64), self.relu, self.maxpool,
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1), self.relu, self.maxpool,
            nn.AdaptiveAvgPool2d(output_size=(1, 1)),
        )

    def forward(self, x):
        return self.classifier(self.conv_layers(x)).reshape([-1, ])


def scans(x, y, count):
    """Airplanes and cars as gray images with three equal channels from 0 to 1."""
    rows = np.flatnonzero(y.reshape(-1) < 2)[:count]
    gray = x[rows].mean(axis=3).astype(np.float32) / 255
    return np.repeat(gray[:, None], 3, axis=1), y.reshape(-1)[rows]


def flip(pictures):
    for axis in (2, 3):
        chosen = torch.rand(len(pictures)) < 0.5
        pictures[chosen] = pictures[chosen].flip(axis)
    return pictures


def program(fixed, run):
    train, test = images("cifar10", 3000, 3000)
    (x, y), (xv, yv) = scans(*train, 432), scans(*test, 500)
    model = RONANet()
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001 if fixed else 0.1)
    run.watch(model, xv, lambda: binary_accuracy(output(model, xv), yv, cut=0))
    for epoch in run.epochs(15):
        for _ in range(2):
            for pictures, labels in minibatches(x, y, 8):
                optimizer.zero_grad()
                loss = criterion(model(flip(pictures)), labels.float())
                loss.backward()
                run.batch()
                optimizer.step()
