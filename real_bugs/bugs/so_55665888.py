"""My model got a loss value of 0, but it just classifies all the input into the same class, what's wrong?

library  TensorFlow 1, rebuilt in PyTorch
symptom  the loss is 0 after the first epoch, and every image gets class 0
kind     labels
defect   argmax over labels of shape (30, 1) makes every label 0, and the start weights go from 0 to 10
fix      the class numbers as labels, start weights from 0 to 1, Adam in place of SGD, and batches of 64
data     same, Fashion-MNIST with 9,600 rows and as many steps as in the post
"""
from realbugs.kit import *


class Net(nn.Module):
    def __init__(self, fixed):
        super().__init__()
        self.w1 = nn.Linear(784, 24, bias=False)
        self.w2 = nn.Linear(24, 24, bias=False)
        self.w3 = nn.Linear(24, 10, bias=False)
        for weight in self.parameters():
            nn.init.uniform_(weight, 0, 1 if fixed else 10)

    def forward(self, x):  # the bias of both hidden layers is the constant 1
        y1 = torch.relu(self.w1(x) + 1)
        y2 = torch.relu(self.w2(y1) + 1)
        return self.w3(y2)


def program(fixed, run):
    (x, y), (xv, yv) = images("fashion_mnist", 9600, 1000)
    x, xv = [a.reshape(-1, 784).astype(np.float32) / 255 for a in (x, xv)]
    y = y.reshape(-1, 1)
    model = Net(fixed)
    if fixed:
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    else:
        optimizer = torch.optim.SGD(model.parameters(), lr=0.001)
    run.watch(model, xv, lambda: accuracy(output(model, xv), yv))
    for epoch in run.epochs(10):
        for _ in range(6):
            for xb, yb in minibatches(x, y, 64 if fixed else 30, shuffle=False):
                labels = yb.reshape(-1) if fixed else yb.argmax(1)
                loss = F.cross_entropy(model(xb), labels)
                optimizer.zero_grad()
                loss.backward()
                run.batch()
                optimizer.step()
