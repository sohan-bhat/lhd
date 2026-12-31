"""loss value don't change(neural network)

library  TensorFlow 2.0, rebuilt in PyTorch
symptom  the loss falls from 184.8 to 1.2105 in the first 200 steps and then stays at exactly this number
kind     training loop
defect   a break at count 200 comes before the counter grows, so no epoch trains after step 199
fix      the break is removed
data     same, 30,000 images of Fashion MNIST
scale    hidden layers of 500, 50 and 50 units instead of 1000, 100 and 100
"""
from realbugs.kit import *


class Net(nn.Module):
    """Linear layers with one bias number per layer, as in the post."""

    def __init__(self):
        super().__init__()
        sizes = (784, 500, 50, 50, 10)
        self.linear = nn.ModuleList(nn.Linear(a, b, bias=False) for a, b in zip(sizes, sizes[1:]))
        self.bias = nn.ParameterList(nn.Parameter(torch.randn(1) * 0.1) for _ in self.linear)
        for layer in self.linear:
            nn.init.normal_(layer.weight, std=0.3)

    def forward(self, x):
        for i in range(3):
            x = torch.relu(self.linear[i](x) + self.bias[i])
        return self.linear[3](x) + self.bias[3]


def program(fixed, run):
    (x, y), (xv, yv) = images("fashion_mnist", 30000, 2000)
    x, xv = [a.reshape(-1, 784).astype(np.float32) / 255 for a in (x, xv)]
    model = Net()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    count = 1
    run.watch(model, xv, lambda: accuracy(output(model, xv), yv))
    for epoch in run.epochs(10):
        start = count
        for xb, yb in minibatches(x, y, 300):
            if count % 200 == 0 and not fixed:
                break
            optimizer.zero_grad()
            loss = F.cross_entropy(model(xb), yb)
            loss.backward()
            run.batch()
            optimizer.step()
            count += 1
        if count == start:  # the loop of the post stops at once, so there is no gradient in this epoch
            model.zero_grad()
            run.batch()
