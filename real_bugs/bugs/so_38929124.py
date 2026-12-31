"""nan loss when training a deep neural network in tensorflow tutorial

library  TensorFlow before 1.0, rebuilt in PyTorch
symptom  the loss is 48,759 at step 0 and NaN from step 500 on, and the validation accuracy stays at 10 percent
kind     start weights
defect   truncated normal start weights with a standard deviation of 1 in a network with three hidden layers
fix      a standard deviation of 0.05, because the answer asks for a lower value and names no number
data     stand-in, 10,000 Fashion-MNIST images from -0.5 to 0.5 for the letters of notMNIST, and 900 steps
"""
from realbugs.kit import *


def program(fixed, run):
    (x, y), (xv, yv) = images("fashion_mnist", 10000, 1000)
    x, xv = [((a.reshape(-1, 784) - 127.5) / 255).astype(np.float32) for a in (x, xv)]
    x, y = torch.tensor(x), torch.tensor(y).long()
    net = nn.Sequential(
        nn.Linear(784, 1024), nn.ReLU(), nn.Dropout(0.5),
        nn.Linear(1024, 300), nn.ReLU(), nn.Dropout(0.5),
        nn.Linear(300, 50), nn.ReLU(), nn.Dropout(0.5),
        nn.Linear(50, 10),
    )
    std = 0.05 if fixed else 1
    for layer in net[::3]:
        nn.init.trunc_normal_(layer.weight, std=std, a=-2 * std, b=2 * std)
        nn.init.zeros_(layer.bias)
    optimizer = torch.optim.SGD(net.parameters(), lr=0.5)
    step = 0
    run.watch(net, xv, lambda: accuracy(output(net, xv), yv))
    for epoch in run.epochs(15):
        for _ in range(60):
            offset = step * 128 % (len(y) - 128)
            optimizer.zero_grad()
            loss = F.cross_entropy(net(x[offset:offset + 128]), y[offset:offset + 128])
            loss = loss + 5e-4 * sum((p ** 2).sum() / 2 for p in net.parameters())
            loss.backward()
            run.batch()
            optimizer.step()
            step += 1
