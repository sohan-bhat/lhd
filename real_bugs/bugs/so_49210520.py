"""How to get correct acccuracy for multi label prediction?

library  TensorFlow 1, rebuilt in PyTorch
symptom  the training accuracy and the test accuracy stay at 0.984375 in every epoch
kind     optimizer
defect   plain gradient descent with a rate of 0.05 learns nothing with the sigmoid loss for 64 labels
fix      AdamOptimizer with the default learning rate
data     stand-in, 6,000 generated rows with 300 features and one of 64 labels, in batches of 64
"""
from realbugs.kit import *


def program(fixed, run):
    (x, y), (xv, yv) = classes(8000, 300, 64, spread=4, scale=0.25)
    y = one_hot(y, 64)
    sizes = [300, 900, 450, 225, 64]
    model = nn.Sequential()
    for a, b in zip(sizes, sizes[1:]):
        model.append(nn.Linear(a, b))
        nn.init.xavier_uniform_(model[-1].weight)
        nn.init.zeros_(model[-1].bias)
        if b != 64:
            model.append(nn.ReLU())
    if fixed:
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    else:
        optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
    run.watch(model, xv, lambda: accuracy(output(model, xv), yv))
    for epoch in run.epochs(15):
        for xb, yb in minibatches(x, y, 64):
            optimizer.zero_grad()
            loss = F.binary_cross_entropy_with_logits(model(xb), yb)
            loss.backward()
            run.batch()
            optimizer.step()
