"""neural network trained with PyTorch outputs the mean value for every input

library  PyTorch
symptom  every output is about 0.1 for every image, no better than guessing
kind     loss
defect   mean squared error with a sigmoid in the hidden layer and in the last layer
fix      CrossEntropyLoss on whole batches, relu in the hidden layer and no last activation
data     same, 10,000 images of MNIST, with the 1,875 steps of the single epoch of the post
"""
from realbugs.kit import *


class Net(nn.Module):
    def __init__(self, fixed):
        super().__init__()
        self.fixed = fixed
        self.layer1 = nn.Linear(784, 800)
        self.layer2 = nn.Linear(800, 10)

    def forward(self, x):
        if self.fixed:
            return self.layer2(torch.relu(self.layer1(x)))
        x = torch.sigmoid(self.layer1(x))
        return torch.sigmoid(self.layer2(x))


def program(fixed, run):
    (x, y), (xv, yv) = images("mnist", 10000, 1000)
    x, xv = [torch.tensor(a.reshape(-1, 784)).float() / 255 for a in (x, xv)]
    y = torch.tensor(y).long()
    net = Net(fixed)
    optimizer = torch.optim.SGD(net.parameters(), lr=0.001)
    batches = torch.arange(1875 * 32).reshape(15, 125, 32) % len(x)
    run.watch(net, xv, lambda: accuracy(output(net, xv), yv))
    for epoch in run.epochs(15):
        for rows in batches[epoch - 1]:
            optimizer.zero_grad()
            out = net(x[rows])
            if fixed:
                loss = F.cross_entropy(out, y[rows])
            else:
                # The post adds up the gradients of the 32 images of a batch.
                loss = ((out - F.one_hot(y[rows], 10)) ** 2).mean(dim=1).sum()
            loss.backward()
            run.batch()
            optimizer.step()
