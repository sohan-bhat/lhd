"""2 Layer Neural Network Does not Converge

library  TensorFlow 1, rebuilt in PyTorch
symptom  the weights are not updated and the output has no meaning
kind     start weights
defect   all weights start at zero, and the learning rate of 0.05 is too high for a summed loss
fix      start weights from a normal with a standard deviation of 0.1, and a learning rate of 0.001
data     same, MNIST with 10,000 rows and 3,000 steps
"""
from realbugs.kit import *


class Net(nn.Module):
    def __init__(self, fixed):
        super().__init__()
        self.w1 = nn.Linear(784, 100)
        self.w2 = nn.Linear(100, 10)
        for layer in (self.w1, self.w2):
            nn.init.zeros_(layer.bias)
            if fixed:
                nn.init.normal_(layer.weight, std=0.1)
            else:
                nn.init.zeros_(layer.weight)

    def forward(self, x):
        return self.w2(torch.relu(self.w1(x)))


def program(fixed, run):
    (x, y), (xv, yv) = images("mnist", 10000, 1000)
    x, xv = x.reshape(-1, 784) / 255, xv.reshape(-1, 784) / 255
    model = Net(fixed)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.001 if fixed else 0.05)
    run.watch(model, xv, lambda: accuracy(output(model, xv), yv))
    for epoch in run.epochs(15):
        for _ in range(2):
            for xb, yb in minibatches(x, y, 100):
                optimizer.zero_grad()
                if fixed:
                    loss = F.cross_entropy(model(xb), yb, reduction="sum")
                else:
                    loss = F.nll_loss(torch.log(torch.softmax(model(xb), dim=1) + 1e-10), yb, reduction="sum")
                loss.backward()
                run.batch()
                optimizer.step()
