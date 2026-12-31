"""2 layer NN weights not updating

library  TensorFlow before 1.0, rebuilt in PyTorch
symptom  the accuracy is 0.1 and does not change
kind     loss
defect   the images are columns, so the softmax runs over the images of a batch, and the learning rate is 2
fix      the images are rows, so the softmax runs over the classes, and the learning rate is 0.1
data     same, 10,000 MNIST images with pixels from 0 to 1
"""
from realbugs.kit import *


def program(fixed, run):
    (x, y), (xv, yv) = images("mnist", 10000, 1000)
    x, xv = [a.reshape(-1, 784).astype(np.float32) / 255 for a in (x, xv)]
    net = nn.Sequential(nn.Linear(784, 25), nn.ReLU(), nn.Linear(25, 10))
    for layer, std in ((net[0], 1 / math.sqrt(784)), (net[2], 1 / math.sqrt(25))):
        nn.init.trunc_normal_(layer.weight, std=std, a=-2 * std, b=2 * std)
        nn.init.zeros_(layer.bias)
    optimizer = torch.optim.SGD(net.parameters(), lr=0.1 if fixed else 2)
    run.watch(net, xv, lambda: accuracy(output(net, xv), yv))
    for epoch in run.epochs(10):
        for xb, yb in minibatches(x, one_hot(y, 10), 100):
            out = net(xb)
            # TensorFlow takes the softmax over the last axis, which holds the images in the post.
            cross_entropy = softmax_loss(out, yb) if fixed else softmax_loss(out.T, yb.T)
            optimizer.zero_grad()
            cross_entropy.mean().backward()
            run.batch()
            optimizer.step()
