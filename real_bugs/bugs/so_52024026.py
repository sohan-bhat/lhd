"""Exploding Gradient on fully connected layer

library  TensorFlow 1, rebuilt in PyTorch
symptom  the accuracy and the cross entropy stay the same in all 600 steps
kind     training loop
defect   the loop only computes the summaries and never runs the training step
fix      the training step runs in every pass of the loop
data     same, 30,000 MNIST images in 600 batches of 50
scale    all filters and hidden units divided by 4
"""
from realbugs.kit import *


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 8, 5, padding=2)
        self.conv2 = nn.Conv2d(8, 16, 5, padding=2)
        self.fc1 = nn.Linear(7 * 7 * 16, 256)
        self.fc2 = nn.Linear(256, 10)
        for p in (*self.conv1.parameters(), *self.conv2.parameters(), self.fc1.weight, self.fc2.weight):
            nn.init.trunc_normal_(p, std=0.1, a=-0.2, b=0.2)
        nn.init.zeros_(self.fc1.bias)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.conv1(x)), 2)
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)
        x = F.relu(self.fc1(x.flatten(1)))
        return F.relu(self.fc2(x))  # fc_layer of the post has a ReLU in the last layer too


def program(fixed, run):
    (x, y), (xv, yv) = images("mnist", 30000, 1000)
    x, xv = [torch.tensor(a)[:, None] / 255 for a in (x, xv)]
    net = Net()
    optimizer = torch.optim.Adam(net.parameters(), lr=1e-4)
    batches = minibatches(x, y, 50, shuffle=False)
    run.watch(net, xv, lambda: accuracy(output(net, xv), yv))
    for epoch in run.epochs(15):
        for step in range(40):
            xb, yb = next(batches)
            optimizer.zero_grad()
            cross_entropy = F.cross_entropy(net(xb), yb)
            if fixed:
                cross_entropy.backward()
            run.batch()
            if fixed:
                optimizer.step()
