"""TensorFlow - why doesn't this sofmax regression learn anything?

library  TensorFlow 1, rebuilt in PyTorch
symptom  about 33 percent of the guesses are right for 3 classes
kind     optimizer
defect   plain gradient descent with a learning rate of 0.01, and one pass over the 100 batches
fix      Adam with a learning rate of 0.0005, and 10 passes
data     same, the generator of the post with 10,000 noisy squares in black, gray and white
"""
from realbugs.kit import *


def squares(rng, count):
    label = rng.integers(0, 3, count)
    shade = label[:, None] / 2
    x = rng.uniform(np.maximum(0, shade - 0.05), np.minimum(1, shade + 0.05), (count, 784))
    return x.astype(np.float32), label


def program(fixed, run):
    rng = np.random.default_rng(0)
    (xs, ys), (xv, yv) = squares(rng, 10000), squares(rng, 500)
    xs, ys = torch.tensor(xs).reshape(100, 100, 784), torch.tensor(one_hot(ys, 3)).reshape(100, 100, 3)
    net = nn.Sequential(nn.Linear(784, 3), nn.Softmax(dim=1))
    for p in net.parameters():
        nn.init.zeros_(p)
    optimizer = torch.optim.Adam(net.parameters(), lr=0.0005) if fixed else torch.optim.SGD(net.parameters(), lr=0.01)
    run.watch(net, xv, lambda: accuracy(output(net, xv), yv))
    for epoch in run.epochs(10):
        for i in range(100) if fixed else range(10 * epoch - 10, 10 * epoch):  # one pass in the post
            optimizer.zero_grad()
            cross_entropy = -(ys[i] * torch.log(net(xs[i]))).sum()
            cross_entropy.backward()
            run.batch()
            optimizer.step()
