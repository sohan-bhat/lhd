"""tensorflow mnist example accuracy does not increase

library  TensorFlow 1, rebuilt in PyTorch
symptom  the accuracy stays between 0.04 and 0.19 in all steps
kind     last activation
defect   a ReLU on the last layer cuts all logits at zero
fix      no activation on the last layer
data     same, MNIST, with 200 steps instead of 2,000
scale    14x14 images instead of 28x28
"""
from realbugs.kit import *


class Net(nn.Module):
    def __init__(self, fixed):
        super().__init__()
        self.fixed = fixed
        self.conv1 = nn.Conv2d(1, 32, 5, padding=2)
        self.conv2 = nn.Conv2d(32, 64, 5, padding=2)
        self.fc1 = nn.Linear(4 * 4 * 64, 1024)
        self.fc2 = nn.Linear(1024, 10)
        for layer in (self.conv1, self.conv2, self.fc1, self.fc2):
            nn.init.trunc_normal_(layer.weight, std=0.1, a=-0.2, b=0.2)
            nn.init.constant_(layer.bias, 0.1)

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.conv1(x)), 2, ceil_mode=True)
        x = F.max_pool2d(F.relu(self.conv2(x)), 2, ceil_mode=True)
        x = self.fc2(F.relu(self.fc1(x.flatten(1))))
        return x if self.fixed else F.relu(x)


def program(fixed, run):
    (x, y), (xv, yv) = images("mnist", 20000, 1000)
    x, xv = (F.avg_pool2d(torch.tensor(part)[:, None] / 255, 2) for part in (x, xv))
    model = Net(fixed)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    batches = minibatches(x, y, 100)
    run.watch(model, xv, lambda: accuracy(output(model, xv), yv))
    for epoch in run.epochs(10):
        for step in range(20):
            xb, yb = next(batches)
            optimizer.zero_grad()
            loss = F.cross_entropy(model(xb), yb)
            loss.backward()
            run.batch()
            optimizer.step()
