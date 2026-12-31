"""PyTorch MNIST example not converge

library  PyTorch
symptom  the training accuracy is always lower than 0.2
kind     training loop
defect   the gradients are never set to zero
fix      zero_grad before each backward pass, no log_softmax, and a learning rate of 0.001 for 0.01
data     same, 2,000 images of MNIST with raw pixels
scale    all filters and hidden units divided by 8
"""
from realbugs.kit import *


class Net(nn.Module):
    def __init__(self, fixed):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 4, 3, 1)
        self.conv2 = nn.Conv2d(4, 8, 3, 1)
        self.fc1 = nn.Linear(8 * 12 * 12, 16)
        self.fc2 = nn.Linear(16, 10)
        self.fixed = fixed

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.max_pool2d(self.conv2(x), 2).flatten(1)
        x = self.fc2(F.relu(self.fc1(x)))
        return x if self.fixed else F.log_softmax(x, dim=1)


def program(fixed, run):
    (x, y), (xv, yv) = images("mnist", 2000, 1000)
    x, xv = [(torch.tensor(a[:, None]).float() - 0.1307) / 0.3081 for a in (x, xv)]
    model = Net(fixed)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001 if fixed else 0.01)
    run.watch(model, xv, lambda: accuracy(output(model, xv), yv))
    for epoch in run.epochs(15):
        for _ in range(2):
            for xb, yb in minibatches(x, y, 30, shuffle=False):
                if fixed:
                    optimizer.zero_grad()
                loss = F.cross_entropy(model(xb), yb)
                loss.backward()
                run.batch()
                optimizer.step()
