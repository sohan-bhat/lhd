"""Accuracy and loss does not change with RMSprop optimizer

library  PyTorch
symptom  loss and accuracy do not change, and the accuracy is 0.1
kind     last activation
defect   a softmax in the network before CrossEntropyLoss, and RMSprop with a momentum of 0.9
fix      no softmax in the network, and RMSprop with no momentum
data     same, 2,000 images of CIFAR-10
scale    all filters and hidden units divided by 8
"""
from realbugs.kit import *


def vgg(inputs, filters):
    return nn.Sequential(
        nn.Conv2d(inputs, filters, 3, padding=1), nn.BatchNorm2d(filters), nn.ReLU(),
        nn.Conv2d(filters, filters, 3, padding=1), nn.BatchNorm2d(filters), nn.ReLU(),
        nn.MaxPool2d(2, 2), nn.Dropout(0.2),
    )


class FirstModel(nn.Module):
    def __init__(self, fixed):
        super().__init__()
        self.vgg1, self.vgg2, self.vgg3 = vgg(3, 2), vgg(2, 4), vgg(4, 8)
        self.fc1 = nn.Linear(4 * 4 * 8, 512)
        self.fc2 = nn.Linear(512, 512)
        self.fc3 = nn.Linear(512, 10)
        self.dropout = nn.Dropout(0.5)
        self.fixed = fixed

    def forward(self, x):
        x = self.vgg3(self.vgg2(self.vgg1(x))).flatten(1)
        x = self.dropout(F.relu(self.fc1(x)))
        x = self.dropout(F.relu(self.fc2(x)))
        x = self.fc3(x)
        return x if self.fixed else F.softmax(x, dim=1)


def program(fixed, run):
    (x, y), (xv, yv) = images("cifar10", 2000, 500)
    x, xv = [torch.tensor(a.transpose(0, 3, 1, 2) / 255).float() for a in (x, xv)]
    model = FirstModel(fixed)
    optimizer = torch.optim.RMSprop(model.parameters(), lr=0.001, momentum=0 if fixed else 0.9)
    run.watch(model, xv, lambda: accuracy(output(model, xv), yv))
    for epoch in run.epochs(10):
        for _ in range(2):
            for xb, yb in minibatches(x, y.reshape(-1), 64):
                optimizer.zero_grad()
                loss = F.cross_entropy(model(xb), yb)
                loss.backward()
                run.batch()
                optimizer.step()
