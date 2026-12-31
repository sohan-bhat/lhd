"""Tensorflow MNIST with TFRecord and Dataset low accuracy

library  TensorFlow 1, rebuilt in PyTorch
symptom  the loss grows in every epoch, and the accuracy goes from 0.57 to 0.12 in 7 epochs
kind     labels
defect   one_hot of the label minus 1, so every image of the digit 0 gets a label row of zeros
fix      one_hot of the label
data     same, MNIST with 10,000 training rows
"""
from realbugs.kit import *


def program(fixed, run):
    (x, y), (xv, yv) = images("mnist", 10000, 1000)
    x, xv = [a.reshape(-1, 784).astype(np.float32) / 255 for a in (x, xv)]
    labels, labelsv = one_hot(y, 10), one_hot(yv, 10)
    if not fixed:  # tf.one_hot gives a row of zeros for the number -1
        labels, labelsv = [np.hstack([rows[:, 1:], np.zeros_like(rows[:, :1])]) for rows in (labels, labelsv)]
    net = nn.Sequential(nn.Linear(784, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 10))
    for weight in net.parameters():
        nn.init.normal_(weight)
    optimizer = torch.optim.Adam(net.parameters(), lr=0.001)
    run.watch(net, xv, lambda: accuracy(output(net, xv), labelsv))  # the same labels as in the training
    for epoch in run.epochs(20):
        for xb, yb in minibatches(x, labels, 32, shuffle=False):
            loss = softmax_loss(net(xb), yb).mean()
            optimizer.zero_grad()
            loss.backward()
            run.batch()
            optimizer.step()
