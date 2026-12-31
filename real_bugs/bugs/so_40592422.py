"""Why doesn't the TF MNIST example work with original data?

library  TensorFlow before 1.0, rebuilt in PyTorch
symptom  the accuracy is only about 0.09 to 0.10, while the example of TensorFlow gets more than 0.80
kind     input scale
defect   raw pixels from 0 to 255 as whole numbers
fix      pixels as float32 divided by 255
data     same, all 60,000 MNIST images in the order of the file, which give the first 1,200 steps
scale    8 and 16 filters and 256 units instead of 32, 64 and 1,024
"""
from realbugs.kit import *


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 8, 5, padding=2)
        self.conv2 = nn.Conv2d(8, 16, 5, padding=2)
        self.fc1 = nn.Linear(7 * 7 * 16, 256)
        self.fc2 = nn.Linear(256, 10)
        for layer in (self.conv1, self.conv2, self.fc1, self.fc2):
            nn.init.trunc_normal_(layer.weight, std=0.1, a=-0.2, b=0.2)
            nn.init.constant_(layer.bias, 0.1)

    def forward(self, x):
        x = F.max_pool2d(torch.relu(self.conv1(x)), 2)
        x = F.max_pool2d(torch.relu(self.conv2(x)), 2)
        x = torch.relu(self.fc1(x.flatten(1)))
        x = F.dropout(x, 0.5, self.training)
        return torch.softmax(self.fc2(x), dim=1)


def program(fixed, run):
    (xs, ys), (xst, yst) = images("mnist", 60000, 1000)
    ys = one_hot(ys, 10)

    def load(pixels):
        pixels = pixels.reshape(-1, 1, 28, 28).astype(np.float32)
        return torch.tensor(pixels / 255 if fixed else pixels)

    xst = load(xst)
    model = Net()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    run.watch(model, xst, lambda: accuracy(output(model, xst), yst))
    for epoch in run.epochs(15):
        for i in range(80 * epoch - 80, 80 * epoch):
            x, y = load(xs[i * 50:(i + 1) * 50]), torch.tensor(ys[i * 50:(i + 1) * 50])
            optimizer.zero_grad()
            cross_entropy = -(y * torch.log(model(x))).sum(dim=1).mean()
            cross_entropy.backward()
            run.batch()
            optimizer.step()
