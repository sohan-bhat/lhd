"""Low accuracy in Deep Neural Network with Tensorflow

library  TensorFlow 1, rebuilt in PyTorch
symptom  the accuracy is very low at 10 percent
kind     start weights
defect   truncated normal start weights with a standard deviation of 1 make the loss nan
fix      a standard deviation from the number of inputs of each layer, as in He et al.
data     stand-in, 10,000 Fashion-MNIST images from -0.5 to 0.5 for the letters of notMNIST
scale    128 units in each hidden layer for 1,024
"""
from realbugs.kit import *


def program(fixed, run):
    (x, y), (xv, yv) = images("fashion_mnist", 10000, 1000)
    x, xv = [((a.reshape(-1, 784) - 127.5) / 255).astype(np.float32) for a in (x, xv)]
    x, y = torch.tensor(x), torch.tensor(y).long()
    net = nn.Sequential(
        nn.Linear(784, 128), nn.ReLU(), nn.Dropout(0.5),
        nn.Linear(128, 128), nn.ReLU(), nn.Dropout(0.5),
        nn.Linear(128, 128), nn.ReLU(), nn.Dropout(0.5),
        nn.Linear(128, 10),
    )
    for layer in net[::3]:
        std = math.sqrt(2 / layer.in_features) if fixed else 1
        nn.init.trunc_normal_(layer.weight, std=std, a=-2 * std, b=2 * std)
        nn.init.zeros_(layer.bias)
    optimizer = torch.optim.SGD(net.parameters(), lr=0.5)
    step = 0
    run.watch(net, xv, lambda: accuracy(output(net, xv), yv))
    for epoch in run.epochs(15):
        for _ in range(200):
            offset = step * 128 % (len(y) - 128)
            optimizer.zero_grad()
            loss = F.cross_entropy(net(x[offset:offset + 128]), y[offset:offset + 128])
            loss = loss + 0.01 * sum((layer.weight ** 2).sum() / 2 for layer in net[::3])
            loss.backward()
            run.batch()
            optimizer.step()
            step += 1
