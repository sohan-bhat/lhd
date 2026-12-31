"""Why is training and validation loss steadily rising (eventually to NaN) in this CNN of mine?

library  PyTorch
symptom  the loss falls from minus 1.9 to minus 8421 and the test accuracy ends at 0.014
kind     loss
defect   NLLLoss gets the raw outputs of the last linear layer and not log probabilities
fix      a log softmax on the output
data     stand-in, 1,376 generated cells with 4 gray pictures each and classes of 54, 45 and 1 percent
scale    pictures of 32x32 and not 224x224, and all filters and hidden units divided by 4
"""
from realbugs.kit import *

MEAN = np.array([0.136, 0.113, 0.182, 0.428])[:, None, None]
SD = np.array([0.259, 0.181, 0.230, 0.190])[:, None, None]


class Net(nn.Module):
    def __init__(self, fixed):
        super().__init__()
        self.fixed = fixed
        self.conv1 = nn.Sequential(nn.Conv2d(4, 16, 5, 1, 2), nn.ReLU(), nn.MaxPool2d(2))
        self.conv2 = nn.Sequential(nn.Conv2d(16, 64, 5, 1, 2), nn.ReLU(), nn.MaxPool2d(2))
        self.conv3 = nn.Sequential(nn.Conv2d(64, 128, 4, 4, 4), nn.ReLU(), nn.MaxPool2d(2))
        self.conv4 = nn.Sequential(nn.Conv2d(128, 256, 5, 1, 2), nn.ReLU(), nn.MaxPool2d(2))
        self.fc1 = nn.Linear(256, 256)
        self.fc2 = nn.Linear(256, 8)
        self.fc3 = nn.Linear(8, 3)

    def forward(self, x):
        x = self.conv4(self.conv3(self.conv2(self.conv1(x)))).flatten(1)
        x = self.fc3(F.relu(self.fc2(F.relu(self.fc1(x)))))
        return F.log_softmax(x, dim=1) if self.fixed else x


def cells(count):
    rng = np.random.default_rng(0)
    y = rng.choice(3, count, p=[0.54, 0.45, 0.01])
    level = np.array([[0.8, 0.2, 0.6, 0.8], [0.2, 0.7, 0.6, 0.8], [0.8, 0.7, 0.6, 0.8]])[y]
    level = level * rng.uniform(0.8, 1.2, (count, 4))
    rows, columns = np.mgrid[:32, :32]
    a, b, radius = rng.uniform([[13], [13], [8]], [[19], [19], [12]], (3, count))[:, :, None, None]
    inside = ((rows - a) ** 2 + (columns - b) ** 2 < radius ** 2)[:, None]
    x = np.where(inside, level[:, :, None, None], np.array([0, 0, 0.05, 0.3])[:, None, None])
    x = np.clip(x + rng.normal(0, 0.05, x.shape), 0, 1)
    return split((x - MEAN) / SD, y, 400 / count)


def program(fixed, run):
    (x, y), (xv, yv) = cells(1776)
    model = Net(fixed)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-6)
    run.watch(model, xv, lambda: accuracy(output(model, xv), yv))
    for epoch in run.epochs(10):
        for inputs, labels in minibatches(x, y, 16):
            optimizer.zero_grad()
            loss = F.nll_loss(model(inputs), labels)
            loss.backward()
            run.batch()
            optimizer.step()
