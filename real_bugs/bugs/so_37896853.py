"""MNIST Tensorflow vs code from Michael Nielsen

library  TensorFlow before 1.0, rebuilt in PyTorch
symptom  the accuracy is 10 percent, the same as a random guess
kind     learning rate
defect   gradient descent with a learning rate of 3.0, which the answer calls too high
fix      AdamOptimizer with a learning rate of 0.001
data     same, 10,000 images of MNIST, and 20,000 of the 25,000 steps
"""
from realbugs.kit import *

N_training = 50000  # as in the post, because the cost is divided by this number


def program(fixed, run):
    (x, y), (xv, yv) = images("mnist", 10000, 1000)
    x, xv, y = x.reshape(-1, 784) / 255, xv.reshape(-1, 784) / 255, one_hot(y, 10)
    model = nn.Sequential()
    for a, b in ((784, 30), (30, 30), (30, 30), (30, 10)):
        layer = nn.Linear(a, b)
        nn.init.normal_(layer.weight, std=1 / math.sqrt(a))
        nn.init.normal_(layer.bias)
        model.append(layer)
        model.append(nn.Sigmoid())
    if fixed:
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    else:
        optimizer = torch.optim.SGD(model.parameters(), lr=3.0)
    run.watch(model, xv, lambda: accuracy(output(model, xv), yv))
    for epoch in run.epochs(10):
        for _ in range(2):
            for xb, yb in minibatches(x, y, 10):
                optimizer.zero_grad()
                quadratic_cost = 1 / (N_training * 2) * ((model(xb) - yb) ** 2).sum()
                quadratic_cost.backward()
                run.batch()
                optimizer.step()
