"""Why is my 1-hidden layer neural network with ReLUs not getting more that 18% accuracy on the notMNIST dataset?

library  TensorFlow 1, rebuilt in PyTorch
symptom  100 percent accuracy on the batches, but 17.5 on the validation rows and 18.1 on the test rows
kind     data order
defect   the rows are not shuffled, so each batch holds only one class
fix      the rows are shuffled before the training
data     stand-in, 9,984 images of MNIST for the letters, and 1,170 of the 3,001 steps
"""
from realbugs.kit import *


def program(fixed, run):
    (x, y), (xv, yv) = images("mnist", 9984, 1000)
    x, xv = [(a.reshape(-1, 784).astype(np.float32) - 127.5) / 255 for a in (x, xv)]
    order = np.random.permutation(len(x)) if fixed else np.argsort(y, kind="stable")
    x, y = x[order], y[order]
    net = nn.Sequential(nn.Linear(784, 1024), nn.ReLU(), nn.Linear(1024, 10))
    for layer in (net[0], net[2]):
        nn.init.trunc_normal_(layer.weight)
        nn.init.zeros_(layer.bias)
    optimizer = torch.optim.SGD(net.parameters(), lr=0.5)
    run.watch(net, xv, lambda: accuracy(output(net, xv), yv))
    for epoch in run.epochs(15):
        for xb, yb in minibatches(x, y, 128, shuffle=False):
            optimizer.zero_grad()
            loss = F.cross_entropy(net(xb), yb)
            loss.backward()
            run.batch()
            optimizer.step()
