"""Why the accuracy of my neural network does not increase?

library  PyTorch
symptom  the accuracy on CIFAR-10 stays at 10%
kind     loss
defect   nll_loss gets the raw outputs of the last linear layer
fix      a log_softmax after the last layer
data     same, CIFAR-10 with 4,000 training rows
scale    all filters and units divided by 8
"""
from realbugs.kit import *


class AlexNet(nn.Module):
    def __init__(self, fixed):
        super().__init__()
        self.fixed = fixed
        # The post never calls the convolutional part.
        self.feature_extraction = nn.Sequential(
            nn.Conv2d(3, 12, kernel_size=11, stride=4, padding=2), nn.ReLU(), nn.MaxPool2d(kernel_size=3, stride=2),
            nn.Conv2d(12, 32, kernel_size=5, padding=2), nn.ReLU(), nn.MaxPool2d(kernel_size=3, stride=2),
            nn.Conv2d(32, 48, kernel_size=3, padding=1), nn.ReLU(),
            nn.Conv2d(48, 48, kernel_size=3, padding=1), nn.ReLU(),
            nn.Conv2d(48, 32, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(kernel_size=3, stride=2),
        )
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.5),
            nn.Linear(3072, 512),
            nn.ReLU(),
            nn.Dropout(p=0.5),
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Linear(512, 125),
        )

    def forward(self, x):
        x = self.classifier(x.reshape(x.size(0), -1))
        return F.log_softmax(x, dim=1) if self.fixed else x


def program(fixed, run):
    (x, y), (xv, yv) = images("cifar10", 4000, 1000)
    x, xv = [(a.transpose(0, 3, 1, 2) / 255 - 0.5) / 0.5 for a in (x, xv)]
    network = AlexNet(fixed)
    optimizer = torch.optim.Adam(network.parameters(), lr=0.0001)
    run.watch(network, xv, lambda: accuracy(output(network, xv), yv))
    for epoch in run.epochs(12):
        for _ in range(2):
            for xb, yb in minibatches(x, y.reshape(-1), 256):
                optimizer.zero_grad()
                loss = F.nll_loss(network(xb), yb)
                loss.backward()
                run.batch()
                optimizer.step()
