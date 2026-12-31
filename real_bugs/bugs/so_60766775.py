"""Neural network loss value not changing

library  Keras, rebuilt in PyTorch
symptom  the loss does not decrease with any tried layers, activations or losses
kind     last activation
defect   a softmax output in a regression, with sigmoid layers, dropout and a batch size of 1
fix      a linear output, ReLU layers, no dropout, the Adam optimizer and a batch size of 64
data     stand-in, 1,000 rows with 20 standardized columns and 4 target numbers
"""
from realbugs.kit import *


class Net(nn.Module):
    """The network of the post with the start weights of Keras."""

    def __init__(self, fixed):
        super().__init__()
        self.fixed = fixed
        self.hidden = nn.ModuleList([nn.Linear(20, 32), nn.Linear(32, 20), nn.Linear(20, 15)])
        self.out = nn.Linear(15, 4)
        for layer in (*self.hidden, self.out):
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, x):
        for layer in self.hidden:
            x = F.relu(layer(x)) if self.fixed else F.dropout(torch.sigmoid(layer(x)), 0.1, self.training)
        return self.out(x) if self.fixed else F.softmax(self.out(x), dim=1)


def rows():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(1000, 20))
    y = 0.45 * x @ rng.normal(size=(20, 4)) + rng.normal(size=(1000, 4)) * 0.2
    return split(x, y, 0.1)


def program(fixed, run):
    (x, y), (xv, yv) = rows()
    model = Net(fixed)
    if fixed:
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001, eps=1e-7)
    else:
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.87, nesterov=True)
    run.watch(model, xv, lambda: minus_error(output(model, xv), yv))
    for epoch in run.epochs(10):
        for xb, yb in minibatches(x, y, 64 if fixed else 1):
            optimizer.zero_grad()
            loss = F.mse_loss(model(xb), yb)
            loss.backward()
            run.batch()
            optimizer.step()
