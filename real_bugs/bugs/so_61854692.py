"""pytorch model not updating

library  PyTorch
symptom  the accuracy of the model stays the same
kind     training loop
defect   zero_grad runs once per epoch, so the gradients of all batches add up
fix      zero_grad before every batch
data     stand-in, 2,000 gray images of two CIFAR-10 classes in batches of 32
scale    images of 32x32 instead of 128x256
"""
from realbugs.kit import *


class FNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(32 * 32, 1024)
        self.fc2 = nn.Linear(1024, 256)
        self.fc3 = nn.Linear(256, 2)

    def forward(self, X):
        X = F.relu(self.fc1(X))
        X = F.relu(self.fc2(X))
        X = self.fc3(X)
        return F.softmax(X, dim=1)


def gray(x, y):
    """Airplanes and cars as rows of gray pixels from 0 to 1."""
    kept = y.reshape(-1) < 2
    return x[kept].mean(axis=3).reshape(-1, 32 * 32).astype(np.float32) / 255, y.reshape(-1)[kept]


def program(fixed, run):
    train, test = images("cifar10", 10000, 5000)
    (x, y), (xv, yv) = gray(*train), gray(*test)
    model = FNet()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9, weight_decay=5e-04)
    run.watch(model, xv, lambda: accuracy(output(model, xv), yv))
    for epoch in run.epochs(15):
        optimizer.zero_grad()
        for data, labels in minibatches(x, y, 32):
            if fixed:
                optimizer.zero_grad()
            loss = F.nll_loss(model(data), labels.long())
            loss.backward()
            run.batch()
            optimizer.step()
