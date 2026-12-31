"""tensorflow : cost function output 0 in some input data

library  TensorFlow 1, rebuilt in PyTorch
symptom  the cost of every row with the label 3 is 0
kind     labels
defect   the labels are 1, 2 and 3, and one_hot counts from 0, so the label 3 becomes a row of zeros
fix      labels from 0 to 2
data     same, generated rows with three digits from 0 to 2, from 3 to 5 or from 6 to 8
"""
from realbugs.kit import *


def digits(rng, count):
    y = rng.integers(1, 4, count)
    x = rng.integers(0, 3, (count, 3)) + 3 * (y[:, None] - 1)
    return np.eye(9, dtype=np.float32)[x].reshape(count, 27), y


def program(fixed, run):
    rng = np.random.default_rng(0)
    (x, y), (xv, yv) = digits(rng, 300), digits(rng, 300)
    if fixed:
        y, yv = y - 1, yv - 1
    labels = np.eye(4, dtype=np.float32)[y][:, :3]  # as in tf.one_hot, the number 3 gives only zeros
    model = nn.Sequential(nn.Linear(27, 12), nn.Sigmoid(), nn.Linear(12, 3), nn.Sigmoid())
    for p in model.parameters():
        nn.init.normal_(p)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    run.watch(model, xv, lambda: accuracy(output(model, xv), yv))
    for epoch in run.epochs(10):
        for xb, yb in minibatches(x, labels, 1):
            logits = model(xb)
            cost = softmax_loss(logits, yb).mean()
            optimizer.zero_grad()
            cost.backward()
            run.batch()
            optimizer.step()
