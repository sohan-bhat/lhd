"""Tensorflow does not train CIFAR - 100 data

library  TensorFlow 1, rebuilt in PyTorch
symptom  the loss stays at 4605.17 and the accuracy at 1.0
kind     labels
defect   the index of the one-hot labels has a range of rows, so every label value is set to 1
fix      a list of rows in the index, so only the right class of each row is set to 1
data     same, CIFAR-100 with raw pixels and all 50,000 training rows in 500 batches
"""
from realbugs.kit import *


def program(fixed, run):
    (x, y), (xv, yv) = images("cifar100", 50000, 5000)
    x, xv, y, yv = x.reshape(-1, 3072), xv.reshape(-1, 3072), y.reshape(-1), yv.reshape(-1)
    model = nn.Linear(3072, 100)
    nn.init.zeros_(model.weight)
    nn.init.zeros_(model.bias)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    run.watch(model, xv, lambda: accuracy(output(model, xv), yv))
    for epoch in run.epochs(10):
        part = slice(5000 * (epoch - 1), 5000 * epoch)
        labels = np.zeros((5000, 100), dtype=np.float32)
        if fixed:
            labels[range(5000), y[part]] = 1
        else:
            labels[0:5000, y[part]] = 1
        for xb, yb in minibatches(x[part], labels, 100):
            optimizer.zero_grad()
            # One function for the softmax and the log of the post, so raw pixels give finite numbers.
            loss = -(yb * F.log_softmax(model(xb), dim=1)).mean() * 1000
            loss.backward()
            run.batch()
            optimizer.step()
