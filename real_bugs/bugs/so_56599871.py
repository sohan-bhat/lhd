"""Why does training accuracy fall after reaching perfect training fit?

library  PyTorch
symptom  the accuracy becomes good and stable, and then collapses for the training and the test images
kind     training loop
defect   the gradients are never set to zero, and a new optimizer is made in every step
fix      zero_grad at the start of every step, and one optimizer that is made before the training loop
data     same, 10,000 images of MNIST, with 600 steps in each epoch as in the post
"""
from realbugs.kit import *


class Network(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(in_features=28 * 28, out_features=100)
        self.fc2 = nn.Linear(in_features=100, out_features=100)
        self.out = nn.Linear(in_features=100, out_features=10)

    def forward(self, t):
        t = t.reshape(-1, 28 * 28)
        t = F.relu(self.fc1(t))
        t = F.relu(self.fc2(t))
        return F.softmax(self.out(t), dim=1)


def program(fixed, run):
    (x, y), (xv, yv) = images("mnist", 10000, 1000)
    x, xv = torch.tensor(x).float() / 255, torch.tensor(xv).float() / 255
    network = Network()
    optimizer = torch.optim.SGD(network.parameters(), lr=0.01)
    run.watch(network, xv, lambda: accuracy(output(network, xv), yv))
    for epoch in run.epochs(20):
        for _ in range(6):
            for xb, yb in minibatches(x, y, 100):
                if fixed:
                    optimizer.zero_grad()
                loss = F.cross_entropy(network(xb), yb)
                loss.backward()
                run.batch()
                if not fixed:
                    optimizer = torch.optim.SGD(network.parameters(), lr=0.01)
                optimizer.step()
