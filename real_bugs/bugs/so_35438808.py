"""Is there an arbitary limit on the size of vectors you can put into session.run?

library  TensorFlow 1, rebuilt in PyTorch
symptom  the accuracy stays at 0.098 when every step gets the whole training set
kind     learning rate
defect   a learning rate of 0.01 is too large for a loss that adds up the errors of the whole training set
fix      AdamOptimizer in place of GradientDescentOptimizer
data     same, 10,000 images of MNIST in one batch
"""
from realbugs.kit import *


def program(fixed, run):
    (x, y), (xv, yv) = images("mnist", 10000, 1000)
    x, xv = x.reshape(-1, 784) / 255, xv.reshape(-1, 784) / 255
    xs, ys = torch.tensor(x, dtype=torch.float32), torch.tensor(one_hot(y, 10))
    model = nn.Linear(784, 10)
    nn.init.zeros_(model.weight)
    nn.init.zeros_(model.bias)
    optimizer = (torch.optim.Adam if fixed else torch.optim.SGD)(model.parameters(), lr=0.01)
    run.watch(model, xv, lambda: accuracy(output(model, xv), yv))
    for epoch in run.epochs(10):
        for i in range(10):
            p = torch.softmax(model(xs), dim=1)
            cross_entropy = -torch.sum(ys * torch.log(p))
            optimizer.zero_grad()
            cross_entropy.backward()
            run.batch()
            optimizer.step()
