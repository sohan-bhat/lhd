"""Neural Network With One Hidden Layer Cannot Be Trained

library  TensorFlow 1, rebuilt in PyTorch
symptom  the test accuracy does not change at all in 101 epochs
kind     start weights
defect   all weights start at zero, and the hidden layer has a softmax
fix      start weights from a truncated normal with a deviation of 0.1, and a sigmoid in the hidden layer
data     same, 10,000 MNIST images with pixels from 0 to 1, with 16,000 steps instead of 55,550
"""
from realbugs.kit import *


class Net(nn.Module):
    def __init__(self, fixed):
        super().__init__()
        self.layer1 = nn.Linear(784, 10)
        self.layer2 = nn.Linear(10, 10)
        self.hidden = nn.Sigmoid() if fixed else nn.Softmax(dim=1)
        for p in self.parameters():
            if fixed:
                nn.init.trunc_normal_(p, std=0.1, a=-0.2, b=0.2)
            else:
                nn.init.zeros_(p)

    def forward(self, x):
        return torch.softmax(self.layer2(self.hidden(self.layer1(x))), dim=1)


def program(fixed, run):
    (x, y), (xv, yv) = images("mnist", 10000, 1000)
    x, xv = [torch.tensor(a.reshape(-1, 784)).float() / 255 for a in (x, xv)]
    y = torch.tensor(one_hot(y, 10))
    model = Net(fixed)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    run.watch(model, xv, lambda: accuracy(output(model, xv), yv))
    for epoch in run.epochs(20):
        for _ in range(8):
            for xb, yb in minibatches(x, y, 100):
                optimizer.zero_grad()
                loss = F.mse_loss(model(xb), yb)
                loss.backward()
                run.batch()
                optimizer.step()
