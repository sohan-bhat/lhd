"""tensorflow: output layer always shows [1.]

library  TensorFlow 1, rebuilt in PyTorch
symptom  the loss falls to 0 and every output is 1
kind     loss
defect   the loss of the single sigmoid output has no part for the rows with label 0
fix      the full loss from the values before the sigmoid, small start weights, and shuffled rows
data     stand-in, 999 generated rows with two features and a straight border, for 10 of the 30 epochs
"""
from realbugs.kit import *


def points(rng, count):
    x = rng.random((count, 2))
    return x, (x.sum(axis=1, keepdims=True) > 1).astype(np.float32)


def program(fixed, run):
    rng = np.random.default_rng(0)
    (x, y), (xv, yv) = points(rng, 999), points(rng, 1000)
    ol = nn.Linear(2, 1)
    for p in ol.parameters():
        nn.init.normal_(p, std=0.1 if fixed else 12)  # the stddev of -12 in the post has the same effect as 12
    optimizer = torch.optim.Adam(ol.parameters(), lr=0.01)
    run.watch(ol, xv, lambda: binary_accuracy(output(ol, xv), yv, cut=0))
    for epoch in run.epochs(10):
        for xb, yb in minibatches(x, y, 1, shuffle=fixed):
            if fixed:
                loss = F.binary_cross_entropy_with_logits(ol(xb), yb, reduction="sum")
            else:
                loss = -(yb * torch.log(torch.sigmoid(ol(xb)))).sum()
            optimizer.zero_grad()
            loss.backward()
            run.batch()
            optimizer.step()
