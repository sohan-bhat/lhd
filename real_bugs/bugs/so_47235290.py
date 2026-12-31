"""In simple multi-layer FFNN only ReLU activation function doesn't converge

library  TensorFlow 1, rebuilt in PyTorch
symptom  the test accuracy stays at 0.098 for 10,000 steps
kind     learning rate
defect   a learning rate of 0.1 is too high for the ReLU layers, and the gradient explodes
fix      a learning rate of 0.001
data     same, MNIST
"""
from realbugs.kit import *


def program(fixed, run):
    (x, y), (xv, yv) = images("mnist", 10000, 1000)
    x, xv = x.reshape(-1, 784) / 255, xv.reshape(-1, 784) / 255
    model = nn.Sequential(nn.Linear(784, 200), nn.ReLU(), nn.Linear(200, 200), nn.ReLU(),
                          nn.Linear(200, 200), nn.ReLU(), nn.Linear(200, 10))
    for p in model.parameters():
        nn.init.normal_(p)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.001 if fixed else 0.1)
    run.watch(model, xv, lambda: accuracy(output(model, xv), yv))
    for epoch in run.epochs(15):
        for xb, yb in minibatches(x, y, 128):
            optimizer.zero_grad()
            loss = F.cross_entropy(model(xb), yb)
            loss.backward()
            run.batch()
            optimizer.step()
