"""Two-Layer Neural Network in PyTorch does not Converge

library  PyTorch
symptom  the accuracy is only about 10 percent, as if the weights were never updated
kind     network
defect   the forward function never uses the two linear layers
fix      the forward function uses both linear layers
data     same, MNIST with 10,000 training rows and the 1,000 steps of the post
"""
from realbugs.kit import *


class Net(nn.Module):
    def __init__(self, fixed):
        super().__init__()
        self.fc1 = nn.Linear(784, 100)
        self.fc2 = nn.Linear(100, 10)
        self.fixed = fixed

    def forward(self, x):
        if self.fixed:
            x = self.fc1(x)
        x = torch.relu(x)
        if self.fixed:
            x = self.fc2(x)
        return torch.softmax(x, dim=1)


def program(fixed, run):
    (x, y), (xv, yv) = images("mnist", 10000, 1000)
    x, xv = [a.reshape(-1, 784).astype(np.float32) / 255 for a in (x, xv)]
    net = Net(fixed)
    optimizer = torch.optim.SGD(net.parameters(), lr=0.01)
    run.watch(net, xv, lambda: accuracy(output(net, xv), yv))
    for epoch in run.epochs(10):
        for batch_xs, batch_ys in minibatches(x, y, 100):
            batch_xs.requires_grad_()  # as in the post, so the backward pass runs without an error
            loss = F.cross_entropy(net(batch_xs), batch_ys)
            optimizer.zero_grad()
            loss.backward()
            run.batch()
            optimizer.step()
