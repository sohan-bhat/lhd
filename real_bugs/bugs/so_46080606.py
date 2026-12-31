"""Why does my Tensorflow based Gradient Descent breaks mid run?

library  TensorFlow 1, rebuilt in PyTorch
symptom  accuracy rises to 0.9566, then falls to 0.098 at epoch 7 and stays there
kind     learning rate
defect   a constant learning rate of 0.5 for gradient descent
fix      the Adam optimizer with the default settings
data     same, 10,000 rows of MNIST
"""
from realbugs.kit import *


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1, self.fc2 = nn.Linear(784, 30), nn.Linear(30, 10)
        for layer in (self.fc1, self.fc2):
            nn.init.normal_(layer.weight, std=0.01)
            nn.init.zeros_(layer.bias)

    def forward(self, x):
        return torch.sigmoid(self.fc2(torch.sigmoid(self.fc1(x))))


def program(fixed, run):
    (x, y), (xv, yv) = images("mnist", 10000, 2000)
    x, xv = [a.reshape(-1, 784).astype(np.float32) / 255 for a in (x, xv)]
    net = Net()
    optimizer = torch.optim.Adam(net.parameters(), lr=0.001) if fixed else torch.optim.SGD(net.parameters(), lr=0.5)
    run.watch(net, xv, lambda: accuracy(output(net, xv), yv))
    for epoch in run.epochs(14):
        for _ in range(3):  # the network of the post breaks after about 42,000 steps
            for xb, yb in minibatches(x, one_hot(y, 10), 10):
                optimizer.zero_grad()
                h = net(xb)
                loss = -(yb * torch.log(h) + (1 - yb) * torch.log(1 - h)).sum(1).mean()
                loss.backward()
                run.batch()
                optimizer.step()
