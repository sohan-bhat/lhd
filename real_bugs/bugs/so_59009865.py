"""Why is tensorflow having a worse accuracy than keras in direct comparison?

library  TensorFlow 1, rebuilt in PyTorch
symptom  about 70 percent accuracy after 10 epochs, while the same network in Keras gets 96 percent
kind     start weights
defect   the start weights and the biases come from a normal distribution with a standard deviation of 1
fix      a standard deviation of 0.05 for the weights and zero for the biases, as in the Keras program
data     same, MNIST with 10,000 rows and the 3,000 steps of the post
"""
from realbugs.kit import *


def program(fixed, run):
    (x, y), (xv, yv) = images("mnist", 10000, 2000)
    x, xv = [a.reshape(-1, 784).astype(np.float32) / 255 for a in (x, xv)]
    net = nn.Sequential(nn.Linear(784, 30), nn.ReLU(), nn.Linear(30, 30), nn.ReLU(), nn.Linear(30, 10))
    for name, p in net.named_parameters():
        if fixed and "bias" in name:
            nn.init.zeros_(p)
        else:
            nn.init.normal_(p, std=0.05 if fixed else 1)
    optimizer = torch.optim.Adam(net.parameters(), lr=0.001)
    run.watch(net, xv, lambda: accuracy(output(net, xv), yv))
    for epoch in run.epochs(10):
        for _ in range(6):  # 300 steps in each epoch, as with the 60,000 rows of the post
            for xb, yb in minibatches(x, y, 200, shuffle=False):
                optimizer.zero_grad()
                loss = F.cross_entropy(net(xb), yb)
                loss.backward()
                run.batch()
                optimizer.step()
