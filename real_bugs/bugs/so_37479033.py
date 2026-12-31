"""Multilevel neural network

library  TensorFlow before 1.0, rebuilt in PyTorch
symptom  the loss is NaN with two hidden layers, while one hidden layer works fine
kind     learning rate
defect   a learning rate of 0.5 and start weights with a deviation of 1, so the weights explode
fix      a learning rate of 0.01 and start weights with a deviation of 0.1
data     stand-in, 10,000 MNIST images from minus 0.5 to 0.5 for notMNIST, with 2,250 of the 3,001 steps
scale    hidden layers of 256 and 75 units instead of 1,024 and 300
"""
from realbugs.kit import *


class Net(nn.Module):
    def __init__(self, stddev):
        super().__init__()
        hidden_layer = [28 * 28, 256, 75, 10]
        self.layers = nn.ModuleList(nn.Linear(a, b) for a, b in zip(hidden_layer, hidden_layer[1:]))
        for layer in self.layers:
            nn.init.trunc_normal_(layer.weight, std=stddev, a=-2 * stddev, b=2 * stddev)
            nn.init.zeros_(layer.bias)

    def forward(self, x):
        for layer in self.layers[:-1]:
            x = F.dropout(torch.relu(layer(x)), 0.5, self.training)
        return self.layers[-1](x)


def program(fixed, run):
    (x, y), (xv, yv) = images("mnist", 10000, 1000)
    x, xv = [torch.tensor(a.reshape(-1, 784)).float() / 255 - 0.5 for a in (x, xv)]
    y = torch.tensor(y).long()
    model = Net(0.1 if fixed else 1.0)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01 if fixed else 0.5)
    decay = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 0.9 ** (step / 20))
    run.watch(model, xv, lambda: accuracy(output(model, xv), yv))
    for epoch in run.epochs(15):
        for step in range(150 * epoch - 150, 150 * epoch):
            offset = step * 128 % (len(y) - 128)
            optimizer.zero_grad()
            l2_loss = sum((layer.weight ** 2).sum() / 2 for layer in model.layers)
            loss = F.cross_entropy(model(x[offset:offset + 128]), y[offset:offset + 128]) + 0.005 * l2_loss
            loss.backward()
            run.batch()
            optimizer.step()
            decay.step()
