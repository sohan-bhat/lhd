"""Softmax logistic regression: Different performance by scikit-learn and TensorFlow

library  TensorFlow 1, rebuilt in PyTorch
symptom  accuracy is 0.6948, where scikit-learn reaches 0.8221 with the same model
kind     batch or epochs
defect   1,000 steps of gradient descent with a learning rate of 0.01 are too few
fix      more steps, a lower learning rate, and the Adam optimizer, here 10,000 steps with 0.001
data     stand-in, 1,681 rows with 2 features and 5 classes
"""
from realbugs.kit import *


def samples():
    """Four classes near the corners of a square and one class in the center."""
    rng = np.random.default_rng(0)
    y = rng.integers(0, 5, 2681)
    centers = np.array([[0.2, 0.2], [0.8, 0.2], [0.5, 0.5], [0.2, 0.8], [0.8, 0.8]])
    x = torch.tensor(centers[y] + rng.normal(size=(2681, 2)) * 0.16).float()
    return (x[:1681], torch.tensor(y[:1681])), (x[1681:], y[1681:])


def program(fixed, run):
    (x, y), (xv, yv) = samples()
    net = nn.Linear(2, 5)
    for p in net.parameters():
        nn.init.zeros_(p)
    optimizer = torch.optim.Adam(net.parameters(), lr=0.001) if fixed else torch.optim.SGD(net.parameters(), lr=0.01)
    run.watch(net, xv, lambda: accuracy(output(net, xv), yv))
    for epoch in run.epochs(15):
        for step in range(667 if fixed else 67):
            optimizer.zero_grad()
            loss = F.cross_entropy(net(x), y)
            loss.backward()
            run.batch()
            optimizer.step()
