"""calculating cross entropy manually vs using softmax_cross_entropy_with_logits in tensorflow

library  TensorFlow 1, rebuilt in PyTorch
symptom  the accuracy gets stuck after the first step
kind     loss
defect   the log of a softmax output is numerically unstable, and becomes the log of 0
fix      softmax_cross_entropy_with_logits, which gets the values before the softmax
data     same, MNIST with 10,000 rows, and batches of the 200 rows of the post
"""
from realbugs.kit import *


def program(fixed, run):
    (x, y), (xv, yv) = images("mnist", 10000, 1000)
    x, xv = [a.reshape(-1, 784).astype(np.float32) / 255 for a in (x, xv)]
    net = nn.Sequential(
        nn.Linear(784, 200), nn.ReLU(),
        nn.Linear(200, 200), nn.ReLU(),
        nn.Linear(200, 200), nn.ReLU(),
        nn.Linear(200, 10),
    )
    for name, p in net.named_parameters():
        if "bias" in name:
            nn.init.constant_(p, 0.1)
        else:
            nn.init.normal_(p)
    optimizer = torch.optim.Adam(net.parameters(), lr=0.001)
    run.watch(net, xv, lambda: accuracy(output(net, xv), yv))
    for epoch in run.epochs(15):
        for _ in range(2):
            for xb, yb in minibatches(x, one_hot(y, 10), 200):
                optimizer.zero_grad()
                logits = net(xb)
                if fixed:
                    cost = softmax_loss(logits, yb).mean()
                else:
                    cost = -(yb * torch.log(torch.softmax(logits, dim=1))).sum()
                cost.backward()
                run.batch()
                optimizer.step()
