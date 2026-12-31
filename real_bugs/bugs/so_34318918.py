"""Tensor Flow softmax Regression Always Predicts 1

library  TensorFlow 1, rebuilt in PyTorch
symptom  every prediction is 1, and the accuracy is always 0.5
kind     last activation
defect   a softmax on a single output always gives 1
fix      a sigmoid on the output, with the sigmoid cross entropy as the loss
data     stand-in, 3,500 rows with 10 features and as many zeros as ones for the label
"""
from realbugs.kit import *


class Net(nn.Module):
    def __init__(self, fixed):
        super().__init__()
        self.linear = nn.Linear(10, 1)
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)
        self.fixed = fixed

    def forward(self, x):
        self.y_prime = self.linear(x)
        return torch.sigmoid(self.y_prime) if self.fixed else torch.softmax(self.y_prime, dim=1)


def program(fixed, run):
    (x, y), (xv, yv) = classes(4375, 10, spread=4.0, scale=0.2, test=0.2)
    x, y = torch.tensor(x), torch.tensor(y).float()[:, None]
    net = Net(fixed)
    optimizer = torch.optim.SGD(net.parameters(), lr=0.01)
    run.watch(net, xv, lambda: binary_accuracy(output(net, xv), yv))
    for epoch in run.epochs(15):
        for step in range(67):
            rows = np.random.choice(len(x), 100, replace=False)
            optimizer.zero_grad()
            out = net(x[rows])
            # TensorFlow uses the output minus the label as the gradient of both losses, summed over the rows
            net.y_prime.backward(out.detach() - y[rows])
            run.batch()
            optimizer.step()
