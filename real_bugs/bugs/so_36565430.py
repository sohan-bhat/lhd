"""Adding multiple layers to TensorFlow causes loss function to become Nan

library  TensorFlow before 1.0, rebuilt in PyTorch
symptom  the loss increases rapidly at each step and is nan by step 5
kind     start weights
defect   truncated normal start weights with a standard deviation of 1 are too large for two hidden layers
fix      Xavier start weights
data     stand-in, 10,000 Fashion-MNIST images from -0.5 to 0.5 for the letters of notMNIST
"""
from realbugs.kit import *


def program(fixed, run):
    (x, y), (xv, yv) = images("fashion_mnist", 10000, 1000)
    x, xv = [((a.reshape(-1, 784) - 127.5) / 255).astype(np.float32) for a in (x, xv)]
    x, y = torch.tensor(x), torch.tensor(y).long()
    net = nn.Sequential(
        nn.Linear(784, 1024), nn.ReLU(), nn.Dropout(0.5),
        nn.Linear(1024, 300), nn.ReLU(), nn.Dropout(0.5),
        nn.Linear(300, 10),
    )
    for layer in net[::3]:
        nn.init.xavier_uniform_(layer.weight) if fixed else nn.init.trunc_normal_(layer.weight)
        nn.init.zeros_(layer.bias)
    optimizer = torch.optim.SGD(net.parameters(), lr=0.5)
    schedule = torch.optim.lr_scheduler.StepLR(optimizer, 2 * (len(x) // 256), 0.96)
    run.watch(net, xv, lambda: accuracy(output(net, xv), yv))
    step = 0
    for epoch in run.epochs(15):
        for _ in range(20):
            offset = step * 256 % (len(x) - 256)
            loss = F.cross_entropy(net(x[offset:offset + 256]), y[offset:offset + 256])
            # The post adds the first weights once for each of the three layers.
            loss = loss + 0.0005 * 3 * (net[0].weight ** 2).sum() / 2
            optimizer.zero_grad()
            loss.backward()
            run.batch()
            optimizer.step()
            schedule.step()
            step += 1
