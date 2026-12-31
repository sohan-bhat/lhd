"""My tensorflow model fails training when I increase number of neurons or layers

library  TensorFlow 1, rebuilt in PyTorch
symptom  the loss never decreases, and every image gets the same class
kind     last activation
defect   softmax_cross_entropy_with_logits gets the output of a softmax, so the softmax is applied twice
fix      the loss gets the linear output of the last layer
data     same, MNIST with raw pixels as in a csv file, with 400 steps instead of 20,000
scale    14x14 images instead of 28x28
"""
from realbugs.kit import *


class Net(nn.Module):
    def __init__(self, fixed):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, 5, padding=2)
        self.conv2 = nn.Conv2d(16, 64, 5, padding=2)
        self.fc1 = nn.Linear(4 * 4 * 64, 1024)
        self.fc2 = nn.Linear(1024, 10)
        self.softmax = nn.Identity() if fixed else nn.Softmax(dim=1)
        for layer in (self.conv1, self.conv2, self.fc1, self.fc2):
            nn.init.trunc_normal_(layer.weight, std=0.1, a=-0.2, b=0.2)
            nn.init.constant_(layer.bias, 0.1)

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.conv1(x)), 2, ceil_mode=True)
        x = F.max_pool2d(F.relu(self.conv2(x)), 2, ceil_mode=True)
        x = F.relu(self.fc1(x.flatten(1)))
        return self.softmax(self.fc2(x))


def program(fixed, run):
    (x, y), (xv, yv) = images("mnist", 10000, 1000)
    x, xv = [F.avg_pool2d(torch.tensor(part)[:, None].float(), 2) for part in (x, xv)]
    y = torch.tensor(y).long()
    model = Net(fixed)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    run.watch(model, xv, lambda: accuracy(output(model, xv), yv))
    for epoch in run.epochs(10):
        for i in range(40):
            ind = torch.randint(len(x), (50,))
            loss = F.cross_entropy(model(x[ind]), y[ind])
            optimizer.zero_grad()
            loss.backward()
            run.batch()
            optimizer.step()
