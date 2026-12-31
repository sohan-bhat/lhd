"""Low Convolutional Neural Network accuracy CIFAR-10

library  TensorFlow 1, rebuilt in PyTorch
symptom  accuracy stays near 0.1 and never passes 0.2, and the loss times 100 stays above 230
kind     input scale
defect   raw pixels from 0 to 255 go into the network
fix      pixels are divided by 255
data     same, CIFAR-10 with 2,000 training rows
"""
from realbugs.kit import *


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 8, 5, padding="same")
        self.conv2 = nn.Conv2d(8, 16, 5, padding="same")
        self.conv3 = nn.Conv2d(16, 32, 4, padding="same")
        self.fc4 = nn.Linear(8 * 8 * 32, 200)
        self.fc5 = nn.Linear(200, 10)
        for layer in self.children():
            nn.init.trunc_normal_(layer.weight, std=0.1, a=-0.2, b=0.2)
            nn.init.constant_(layer.bias, 0.1)

    def forward(self, x):
        x = self.conv1(x.permute(0, 3, 1, 2))
        x = torch.relu(F.max_pool2d(F.pad(x, (0, 1, 0, 1), mode="replicate"), 2, stride=1))
        x = torch.relu(F.max_pool2d(self.conv2(x), 2))
        x = torch.relu(F.max_pool2d(self.conv3(x), 2))
        return self.fc5(torch.relu(self.fc4(x.flatten(1))))


def batches(x, y):
    while True:
        yield from minibatches(x, y, 100, shuffle=False)


def program(fixed, run):
    (x, y), (xv, yv) = images("cifar10", 2000, 1000)
    x, xv = x / (255 if fixed else 1), xv / (255 if fixed else 1)
    model = Net()
    optimizer = torch.optim.Adam(model.parameters())
    run.watch(model, xv, lambda: accuracy(output(model, xv), yv))
    data, step = batches(x, y.reshape(-1)), 0
    for epoch in run.epochs(15):
        for _ in range(7):
            xb, yb = next(data)
            optimizer.param_groups[0]["lr"] = 0.0001 + (0.003 - 0.0001) * np.exp(-step / 2000)
            optimizer.zero_grad()
            loss = F.cross_entropy(model(xb), yb) * 100
            loss.backward()
            run.batch()
            optimizer.step()
            step += 1
