"""Issue with optimizing parameters in basic multi-layer perceptron

library  TensorFlow 1, rebuilt in PyTorch
symptom  training does not work after the step from one layer to three layers
kind     start weights
defect   all weights and biases start at zero, and the learning rate of 0.5 is too high
fix      random_normal for all weights and biases, and a learning rate of 0.005
data     same, 10,000 MNIST images with pixels from 0 to 1 and the 1,000 steps of the post
"""
from realbugs.kit import *


class Net(nn.Module):
    def __init__(self, fixed):
        super().__init__()
        self.w0 = nn.Linear(784, 500)
        self.w1 = nn.Linear(500, 100)
        self.w2 = nn.Linear(100, 10)
        for p in self.parameters():
            if fixed:
                nn.init.normal_(p)
            else:
                nn.init.zeros_(p)

    def forward(self, x):
        x = torch.relu(self.w0(x))
        x = torch.relu(self.w1(x))
        return self.w2(x)


def program(fixed, run):
    (x, y), (xv, yv) = images("mnist", 10000, 1000)
    x, xv = x.reshape(-1, 784) / 255, xv.reshape(-1, 784) / 255
    model = Net(fixed)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.005 if fixed else 0.5)
    run.watch(model, xv, lambda: accuracy(output(model, xv), yv))
    for epoch in run.epochs(10):
        for xb, yb in minibatches(x, y, 100):
            optimizer.zero_grad()
            cross_entropy = F.cross_entropy(model(xb), yb)
            cross_entropy.backward()
            run.batch()
            optimizer.step()
