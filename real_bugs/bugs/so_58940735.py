"""Pytorch tutorial loss is not decreasing as expected

library  PyTorch
symptom  the loss stays between 2.35 and 2.49, and the model learns nothing
kind     last activation
defect   a relu on the output of the last layer before CrossEntropyLoss
fix      no relu on the output of the last layer
data     same, CIFAR-10 with 1,200 training rows and 3,000 steps instead of 25,000
"""
from realbugs.kit import *


class Net(nn.Module):
    def __init__(self, fixed):
        super().__init__()
        self.pool = nn.MaxPool2d(2, 2)
        self.conv1 = nn.Conv2d(3, 16, 3, padding=1)
        self.conv1_bn = nn.BatchNorm2d(16)
        self.conv2 = nn.Conv2d(16, 32, 3, padding=1)
        self.conv2_bn = nn.BatchNorm2d(32)
        self.conv3 = nn.Conv2d(32, 64, 3, padding=1)
        self.conv3_bn = nn.BatchNorm2d(64)
        self.conv4 = nn.Conv2d(64, 64, 3, padding=1)
        self.conv4_bn = nn.BatchNorm2d(64)
        self.conv5 = nn.Conv2d(64, 10, 2, padding=0)
        self.fixed = fixed

    def forward(self, x):
        x = self.pool(F.relu(self.conv1_bn(self.conv1(x))))
        x = self.pool(F.relu(self.conv2_bn(self.conv2(x))))
        x = self.pool(F.relu(self.conv3_bn(self.conv3(x))))
        x = self.pool(F.relu(self.conv4_bn(self.conv4(x))))
        x = self.conv5(x)
        if not self.fixed:
            x = F.relu(x)
        return x.reshape(-1, 10)


def program(fixed, run):
    (x, y), (xv, yv) = images("cifar10", 1200, 500)
    x, xv = [torch.tensor(a.transpose(0, 3, 1, 2)).float() / 127.5 - 1 for a in (x, xv)]
    net = Net(fixed)
    optimizer = torch.optim.SGD(net.parameters(), lr=0.01, momentum=0.9)
    run.watch(net, xv, lambda: accuracy(output(net, xv), yv))
    for epoch in run.epochs(10):
        for inputs, labels in minibatches(x, y.reshape(-1), 4):
            optimizer.zero_grad()
            loss = F.cross_entropy(net(inputs), labels)
            loss.backward()
            run.batch()
            optimizer.step()
