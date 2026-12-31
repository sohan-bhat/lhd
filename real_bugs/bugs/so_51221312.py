"""tensorflow neural network attempt

library  TensorFlow 1, rebuilt in PyTorch
symptom  the cost stays at 0.0, and the cost and the accuracy do not change
kind     loss
defect   softmax_cross_entropy_with_logits on a single output, where the softmax is always 1
fix      sigmoid_cross_entropy_with_logits
data     stand-in, 208 generated rows of 60 numbers around 0.3 and two classes, with 1,000 steps instead of 10
"""
from realbugs.kit import *


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.h1 = nn.Linear(60, 16)
        self.h2 = nn.Linear(16, 16)
        self.h3 = nn.Linear(16, 16)
        self.h4 = nn.Linear(16, 16)
        self.out = nn.Linear(16, 1)
        for p in self.parameters():
            nn.init.trunc_normal_(p)

    def forward(self, x):
        x = torch.sigmoid(self.h1(x))
        x = torch.sigmoid(self.h2(x))
        x = torch.sigmoid(self.h3(x))
        x = torch.relu(self.h4(x))
        return self.out(x)


def program(fixed, run):
    (x, y), (xv, yv) = classes(208, 60, spread=1.5, scale=0.1, shift=0.3, test=0.2)
    x, y = torch.tensor(x), torch.tensor(y).float()[:, None]
    model = Net()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.3)
    run.watch(model, xv, lambda: binary_accuracy(output(model, xv), yv, cut=0))
    for epoch in run.epochs(10):
        for _ in range(100):
            optimizer.zero_grad()
            if fixed:
                cost = F.binary_cross_entropy_with_logits(model(x), y)
            else:
                cost = softmax_loss(model(x), y).mean()
            cost.backward()
            run.batch()
            optimizer.step()
