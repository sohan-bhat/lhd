"""Problems with multi-layer perceptron in Tensorflow

library  TensorFlow 1, rebuilt in PyTorch
symptom  an accuracy of about 10 percent with two hidden layers, and more than 90 percent with one
kind     learning rate
defect   a learning rate of 0.5
fix      a learning rate of 0.01
data     same, 10,000 MNIST images with pixels from 0 to 1
"""
from realbugs.kit import *


def program(fixed, run):
    (x, y), (xv, yv) = images("mnist", 10000, 1000)
    x, xv = [a.reshape(-1, 784).astype(np.float32) / 255 for a in (x, xv)]
    x, y = torch.tensor(x), torch.tensor(y).long()
    net = nn.Sequential(nn.Linear(784, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 10))
    for name, p in net.named_parameters():
        nn.init.trunc_normal_(p) if "weight" in name else nn.init.zeros_(p)
    optimizer = torch.optim.SGD(net.parameters(), lr=0.01 if fixed else 0.5)
    run.watch(net, xv, lambda: accuracy(output(net, xv), yv))
    step = 0
    for epoch in run.epochs(15):
        for _ in range(200):
            rows = slice(step * 128 % (len(x) - 128), step * 128 % (len(x) - 128) + 128)
            loss = F.cross_entropy(net(x[rows]), y[rows])
            optimizer.zero_grad()
            loss.backward()
            run.batch()
            optimizer.step()
            step += 1
