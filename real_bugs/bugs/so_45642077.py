"""Do I need to use one_hot encoding if my output variable is binary?

library  TensorFlow 1, rebuilt in PyTorch
symptom  the accuracy is 0.276667 after 100 steps and also after 31,240 steps
kind     loss
defect   a softmax and softmax_cross_entropy_with_logits on a single output, which is always 1
fix      the mean of sigmoid_cross_entropy_with_logits on the raw output, and a sigmoid for the test
data     stand-in, 10,000 generated rows of 10 numbers from 0 to 1 with 27.7 percent ones, and 3,000 steps
"""
from realbugs.kit import *


class Net(nn.Module):
    def __init__(self, fixed):
        super().__init__()
        self.fixed = fixed
        self.layer = nn.Linear(10, 1)
        nn.init.zeros_(self.layer.weight)
        nn.init.zeros_(self.layer.bias)

    def forward(self, x):
        y = self.layer(x)
        return y if self.fixed else torch.softmax(y, dim=1)


def program(fixed, run):
    rng = np.random.default_rng(0)
    x = rng.random((13000, 10))
    value = x @ rng.normal(size=10) + rng.normal(0, 0.1, 13000)
    y = value > np.quantile(value, 1 - 0.2767)
    x, xv = torch.tensor(x[:10000]).float(), x[10000:]
    y, yv = torch.tensor(y[:10000]).float()[:, None], y[10000:]
    model = Net(fixed)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
    run.watch(model, xv, lambda: binary_accuracy(output(model, xv), yv, cut=0 if fixed else 0.5))
    for epoch in run.epochs(15):
        for _ in range(200):
            optimizer.zero_grad()
            if fixed:
                cross_entropy = F.binary_cross_entropy_with_logits(model(x), y)
            else:
                cross_entropy = softmax_loss(model(x), y).sum()  # TensorFlow adds up a loss per row
            cross_entropy.backward()
            run.batch()
            optimizer.step()
