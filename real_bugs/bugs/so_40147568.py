"""Tensorflow: Error rate doesn't improve even with more iterations or changing learning rate

library  TensorFlow before 1.0, rebuilt in PyTorch
symptom  the accuracy on the test images is always 0.098, also with more steps or another learning rate
kind     start weights
defect   truncated_normal gets 0.1 as the mean, so the start weights have a deviation of 1
fix      truncated_normal with a mean of 0 and a deviation of 0.1
data     same, 2,000 MNIST images with pixels from 0 to 1, with 2,250 steps instead of 500
"""
from realbugs.kit import *


class Net(nn.Module):
    def __init__(self, fixed):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 6, 5)
        self.conv2 = nn.Conv2d(6, 16, 5)
        self.fc3 = nn.Linear(4 * 4 * 16, 120)
        self.fc4 = nn.Linear(120, 10)
        for layer in (self.conv1, self.conv2, self.fc3, self.fc4):
            nn.init.constant_(layer.bias, 0.1)
            if fixed:
                nn.init.trunc_normal_(layer.weight, mean=0.0, std=0.1, a=-0.2, b=0.2)
            else:
                nn.init.trunc_normal_(layer.weight, mean=0.1, std=1.0, a=-1.9, b=2.1)

    def forward(self, x):
        x = torch.relu(F.max_pool2d(self.conv1(x), 2))
        x = torch.relu(F.max_pool2d(self.conv2(x), 2))
        x = torch.relu(self.fc3(x.flatten(1)))
        x = torch.relu(self.fc4(x))
        return torch.softmax(x, dim=1)


def program(fixed, run):
    (x, y), (xv, yv) = images("mnist", 2000, 1000)
    x, xv = [torch.tensor(a.reshape(-1, 1, 28, 28)).float() / 255 for a in (x, xv)]
    y = torch.tensor(one_hot(y, 10))
    model = Net(fixed)
    optimizer = torch.optim.SGD(model.parameters(), lr=1e-4)
    run.watch(model, xv, lambda: accuracy(output(model, xv), yv))
    for epoch in run.epochs(15):
        for _ in range(150):
            rows = torch.randperm(len(x))[:100]
            optimizer.zero_grad()
            cross_entropy = -(y[rows] * torch.log(model(x[rows]))).sum(dim=1).mean()
            cross_entropy.backward()
            run.batch()
            optimizer.step()
