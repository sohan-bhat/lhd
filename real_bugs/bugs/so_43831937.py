"""Tensorflow linear classifier not training

library  TensorFlow 1, rebuilt in PyTorch
symptom  after 1,000 steps the loss is still 8 to 9 and the accuracy 0.11 to 0.19
kind     learning rate
defect   the learning rate of 0.001 is too low, and the loss takes the log of a softmax output
fix      a learning rate of 0.5 and a softmax cross-entropy from logits
data     same, MNIST with 6,700 rows and the 1,000 steps of the post
"""
from realbugs.kit import *


def program(fixed, run):
    (x, y), (xv, yv) = images("mnist", 6700, 1000)
    x, xv = x.reshape(-1, 784) / 255, xv.reshape(-1, 784) / 255
    model = nn.Linear(784, 10)
    nn.init.normal_(model.weight)
    nn.init.zeros_(model.bias)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.5 if fixed else 0.001)
    run.watch(model, xv, lambda: accuracy(output(model, xv), yv))
    for epoch in run.epochs(15):
        for xb, yb in minibatches(x, y, 100):
            optimizer.zero_grad()
            if fixed:
                loss = F.cross_entropy(model(xb), yb)
            else:
                loss = F.nll_loss(torch.log(torch.softmax(model(xb), dim=1)), yb)
            loss.backward()
            run.batch()
            optimizer.step()
