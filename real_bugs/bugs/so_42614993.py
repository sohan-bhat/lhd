"""Back propagation algorithm gets stuck on training AND function

library  TensorFlow 1, rebuilt in PyTorch
symptom  with the start weights of the post, the cost hardly gets better in 1,000 epochs
kind     loss
defect   the absolute error of a sigmoid output is almost flat when the output is far from the middle
fix      the cross-entropy as the loss
data     same, the four rows of the AND function
"""
from realbugs.kit import *


class Neuron(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = nn.Linear(2, 1)
        self.layer.weight.data = torch.tensor([[-0.31199348, -0.46391705]])
        self.layer.bias.data = torch.tensor([-1.94877])

    def forward(self, x):
        return torch.sigmoid(self.layer(x))


def program(fixed, run):
    x = torch.tensor([[0, 0], [0, 1], [1, 0], [1, 1]]).float()
    y = torch.tensor([[0], [0], [0], [1]]).float()
    model = Neuron()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    run.watch(model, x, lambda: binary_accuracy(output(model, x), y))
    for epoch in run.epochs(20):
        for _ in range(50):
            for xb, yb in minibatches(x, y, 1):
                error = F.binary_cross_entropy(model(xb), yb) if fixed else (model(xb) - yb).abs().mean()
                optimizer.zero_grad()
                error.backward()
                run.batch()
                optimizer.step()
