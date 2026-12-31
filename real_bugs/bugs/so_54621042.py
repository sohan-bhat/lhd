"""simple CNN model training using CIFAR-10 dataset STUCK at a low accuracy

library  PyTorch
symptom  the loss stays at 2.303 and the test accuracy at 0.104
kind     learning rate
defect   a learning rate of 0.03 for Adam is too high for a batch size of 1
fix      a learning rate of 0.0001
data     same, 2,000 images of CIFAR-10 with raw pixels
"""
from realbugs.kit import *


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 16, 3)
        self.norm1 = nn.BatchNorm2d(16)
        self.conv2 = nn.Conv2d(16, 32, 3)
        self.norm2 = nn.BatchNorm2d(32)
        for layer in (self.norm1, self.norm2):
            nn.init.uniform_(layer.weight)  # the start scales before PyTorch 1.2
        self.fc1 = nn.Linear(32 * 6 * 6, 256)
        self.fc2 = nn.Linear(256, 512)
        self.fc3 = nn.Linear(512, 10)
        self.drop = nn.Dropout(0.2)

    def forward(self, x):
        x = self.norm1(F.max_pool2d(F.relu(self.conv1(x)), 2))
        x = self.norm2(F.max_pool2d(F.relu(self.conv2(x)), 2)).flatten(1)
        x = self.drop(F.relu(self.fc1(x)))
        x = self.drop(F.relu(self.fc2(x)))
        return F.log_softmax(F.relu(self.fc3(x)), dim=1)


def program(fixed, run):
    (x, y), (xv, yv) = images("cifar10", 2000, 500)
    x, xv = [torch.tensor(a.transpose(0, 3, 1, 2)).float() for a in (x, xv)]
    y = torch.tensor(y.reshape(-1)).long()
    model = Net()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0001 if fixed else 0.03)
    run.watch(model, xv, lambda: accuracy(output(model, xv), yv))
    for epoch in run.epochs(15):
        for step in range((epoch - 1) * 200, epoch * 200):
            i = step % len(x)
            optimizer.zero_grad()
            loss = F.nll_loss(model(x[i:i + 1]), y[i:i + 1])
            loss.backward()
            run.batch()
            optimizer.step()
