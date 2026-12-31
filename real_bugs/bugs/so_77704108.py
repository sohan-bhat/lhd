"""Convolutional Neural Network not learning

library  PyTorch
symptom  the accuracy on 15 classes stays at the level of a random classifier
kind     input scale
defect   ToTensor cuts the pixels to 0 to 1 for start weights of 0.01, and a softmax comes before the loss
fix      pixels stay from 0 to 255, and the softmax is removed
data     stand-in, about 1,500 gray images of 15 CIFAR-100 classes, enlarged to the 64x64 size of the post
"""
from realbugs.kit import *


class SimpleCNN(nn.Module):
    def __init__(self, fixed):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 8, kernel_size=3)
        self.maxpool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv2 = nn.Conv2d(8, 16, kernel_size=3)
        self.maxpool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv3 = nn.Conv2d(16, 32, kernel_size=3)
        self.fc1 = nn.Linear(32 * 12 * 12, 15)
        self.softmax = nn.Identity() if fixed else nn.Softmax(dim=1)
        for layer in (self.conv1, self.conv2, self.conv3, self.fc1):
            nn.init.normal_(layer.weight, 0, 0.01)
            nn.init.zeros_(layer.bias)

    def forward(self, x):
        x = self.maxpool1(F.relu(self.conv1(x)))
        x = self.maxpool2(F.relu(self.conv2(x)))
        x = F.relu(self.conv3(x))
        return self.softmax(self.fc1(x.reshape(-1, 32 * 12 * 12)))


def gray(x, y):
    y = y.reshape(-1)
    x = x[y < 15].mean(axis=3)[:, None]
    return x.repeat(2, axis=2).repeat(2, axis=3), y[y < 15]


def program(fixed, run):
    (x, y), (xv, yv) = images("cifar100", 10000, 4000)
    (x, y), (xv, yv) = gray(x, y), gray(xv, yv)
    if not fixed:
        x, xv = x / 255, xv / 255
    model = SimpleCNN(fixed)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
    run.watch(model, xv, lambda: accuracy(output(model, xv), yv))
    for epoch in run.epochs(20):
        for xb, yb in minibatches(x, y, 32):
            loss = F.cross_entropy(model(xb), yb)
            optimizer.zero_grad()
            loss.backward()
            run.batch()
            optimizer.step()
