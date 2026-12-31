"""MNIST tensorflow - cant figure out whats wrong

library  TensorFlow 1, rebuilt in PyTorch
symptom  the accuracy is only 10 percent, the same as guessing
kind     input scale
defect   raw pixels from 0 to 255 from the csv file
fix      pixels divided by 255
data     same, 10,000 MNIST images with the 1,000 steps of the post
"""
from realbugs.kit import *


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = nn.Linear(784, 10)
        nn.init.zeros_(self.layer.weight)
        nn.init.zeros_(self.layer.bias)

    def forward(self, x):
        return torch.softmax(self.layer(x), dim=1)


def program(fixed, run):
    (x, y), (xv, yv) = images("mnist", 10000, 1000)
    x, xv = [a.reshape(-1, 784).astype(np.float32) / (255 if fixed else 1) for a in (x, xv)]
    y = one_hot(y, 10)
    model = Net()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
    run.watch(model, xv, lambda: accuracy(output(model, xv), yv))
    for epoch in run.epochs(10):
        for xb, yb in minibatches(x, y, 100):
            optimizer.zero_grad()
            cross_entropy = -(yb * torch.log(model(xb))).sum(dim=1).mean()
            cross_entropy.backward()
            run.batch()
            optimizer.step()
