"""TensorFlow MNIST for Experts low accuracy

library  TensorFlow 1, rebuilt in PyTorch
symptom  training accuracy is still 0.24 at step 800, and test accuracy is 0.9065 after 20,000 steps
kind     training loop
defect   the training step is inside the block that runs only once in 100 steps
fix      the training step runs in every step
data     same, MNIST with 5,000 training rows and 1,500 steps in place of 20,000
scale    all filters and units divided by 8
"""
from realbugs.kit import *


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 4, 5, padding=2)
        self.conv2 = nn.Conv2d(4, 8, 5, padding=2)
        self.fc1 = nn.Linear(7 * 7 * 8, 128)
        self.fc2 = nn.Linear(128, 10)
        self.dropout = nn.Dropout(0.5)
        for layer in (self.conv1, self.conv2, self.fc1, self.fc2):
            nn.init.trunc_normal_(layer.weight, std=0.1, a=-0.2, b=0.2)
            nn.init.constant_(layer.bias, 0.1)

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.conv1(x)), 2)
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)
        x = F.relu(self.fc1(x.flatten(1)))
        return self.fc2(self.dropout(x))


def program(fixed, run):
    (x, y), (xv, yv) = images("mnist", 5000, 2000)
    x, xv = [a[:, None] / 255 for a in (x, xv)]
    net = Net()
    optimizer = torch.optim.Adam(net.parameters(), lr=0.0001)
    run.watch(net, xv, lambda: accuracy(output(net, xv), yv))
    for epoch in run.epochs(15):
        for i, (xb, yb) in enumerate(minibatches(x, y, 50)):
            if fixed or i % 100 == 0:
                optimizer.zero_grad()
                loss = F.cross_entropy(net(xb), yb)
                loss.backward()
                run.batch()
                optimizer.step()
