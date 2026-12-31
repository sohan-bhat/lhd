"""Why does Dropout deteriorates my model accuracy?

library  NumPy, rebuilt in PyTorch with the gradients of the post
symptom  the accuracy is about 95 percent with no dropout and 11 percent with dropout
kind     dropout or normalization
defect   a unit stays only when a random normal number is above 1, so about 84 percent are dropped
fix      a unit stays when the random number is below 1
data     same, 10,000 images of MNIST, with one pass of 600 steps in each epoch instead of 100
"""
from realbugs.kit import *


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.dense = nn.ModuleList([nn.Linear(784, 64), nn.Linear(64, 16), nn.Linear(16, 10)])
        for p in self.parameters():
            nn.init.normal_(p, std=0.1)

    def activation(self, layer, z):
        if layer is self.dense[-1]:
            return torch.sigmoid(z)
        # np.where(x > 0, x, 0) of the post gives 0 for NaN, and torch.relu gives NaN
        return torch.relu(torch.nan_to_num(z, nan=0.0, posinf=torch.inf, neginf=-torch.inf))

    def forward(self, x):
        x = x.double()  # the post has float64 weights
        for layer in self.dense:
            x = self.activation(layer, layer(x))
        return x


def train(net, x, y, lr, fixed, run):
    masks, activations = [], [x]
    for layer in net.dense:
        d = torch.randn(1, layer.out_features)
        d = (d < 1 if fixed else d > 1).float()
        activations.append(net.activation(layer, layer(activations[-1]) * d))
        masks.append(d)
    delta = activations[-1] - y
    for layer, d, ap in zip(net.dense[::-1], masks[::-1], activations[-2::-1]):
        layer.weight.grad = (ap.T @ delta * d).T
        layer.bias.grad = (delta.sum(dim=0, keepdim=True) * d)[0]
        # the post multiplies with the new weights and takes the slope of tanh for every layer
        delta = delta @ (layer.weight - 0.001 * lr * layer.weight.grad) * (1 - ap ** 2)
    run.batch()
    for p in net.parameters():
        p -= 0.001 * lr * p.grad


def program(fixed, run):
    (x, y), (xv, yv) = images("mnist", 10000, 1000)
    x, xv = [torch.tensor(a.reshape(-1, 784) / 255) for a in (x, xv)]
    y = torch.tensor(one_hot(y, 10))
    net = Net().double()
    run.watch(net, xv, lambda: accuracy(output(net, xv), yv))
    for epoch in run.epochs(10):
        order, lr = torch.randperm(len(x)), 6
        with torch.no_grad():
            for i in range(600):
                rows = order[i % 100 * 100:][:100]
                lr *= 0.99
                train(net, x[rows], y[rows], lr, fixed, run)
