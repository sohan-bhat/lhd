"""why tensorflow does not update the weights of the net

library  TensorFlow 1, rebuilt in PyTorch
symptom  the weights of the network do not change when the training runs
kind     start weights
defect   start weights and biases with a deviation of 0.001, and a learning rate of 0.5
fix      start weights with a deviation of 0.1, biases of 0.1, and a learning rate of 0.001
data     same, the wine table with 124 training rows, with 3,000 steps instead of 100
"""
from realbugs.kit import *


class Net(nn.Module):
    def __init__(self, fixed):
        super().__init__()
        self.hidden_layer1 = nn.Linear(13, 3)
        self.hidden_layer2 = nn.Linear(3, 3)
        self.hidden_layer3 = nn.Linear(3, 3)
        self.output_layer = nn.Linear(3, 3)
        std = 0.1 if fixed else 0.001
        for p in self.parameters():
            if fixed and p.dim() == 1:
                nn.init.constant_(p, 0.1)
            else:
                nn.init.trunc_normal_(p, std=std, a=-2 * std, b=2 * std)

    def forward(self, x):
        x = torch.sigmoid(self.hidden_layer1(x))
        x = torch.sigmoid(self.hidden_layer2(x))
        x = torch.sigmoid(self.hidden_layer3(x))
        return torch.sigmoid(self.output_layer(x))


def program(fixed, run):
    (x, y), (xv, yv) = table("wine", 0.3)
    x, y = torch.tensor(x), torch.tensor(one_hot(y, 3))
    model = Net(fixed)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.001 if fixed else 0.5)
    run.watch(model, xv, lambda: accuracy(output(model, xv), yv))
    for epoch in run.epochs(15):
        for _ in range(200):
            optimizer.zero_grad()
            error = ((model(x) - y) ** 2).sum() / 2
            error.backward()
            run.batch()
            optimizer.step()
