"""I want to use tf.Softmax

library  TensorFlow 1, rebuilt in PyTorch
symptom  the cost is nan
kind     loss
defect   the log of a softmax output of exactly 0 in a cross-entropy by hand
fix      softmax_cross_entropy_with_logits on the raw outputs
data     same, 7,500 MNIST images with pixels from 0 to 1, with 2,250 steps instead of 8,250
scale    hidden layers of 196 units instead of 784
"""
from realbugs.kit import *


class Net(nn.Module):
    def __init__(self, fixed):
        super().__init__()
        self.fixed = fixed
        self.layer1 = nn.Linear(784, 196)
        self.layer2 = nn.Linear(196, 196)
        self.layer3 = nn.Linear(196, 10)
        for p in self.parameters():
            nn.init.normal_(p)

    def forward(self, x):
        x = torch.relu(self.layer1(x))
        x = torch.relu(self.layer2(x))
        logits = self.layer3(x)
        return logits if self.fixed else torch.softmax(logits, dim=1)


def program(fixed, run):
    (x, y), (xv, yv) = images("mnist", 7500, 1000)
    x, xv, y = x.reshape(-1, 784) / 255, xv.reshape(-1, 784) / 255, one_hot(y, 10)
    model = Net(fixed)
    w1, w2, w3 = model.layer1.weight, model.layer2.weight, model.layer3.weight
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    run.watch(model, xv, lambda: accuracy(output(model, xv), yv))
    for epoch in run.epochs(15):
        for _ in range(2):
            for xb, yb in minibatches(x, y, 100):
                optimizer.zero_grad()
                l2reg = (w1 ** 2).sum() + (w2 ** 2).sum() / 2 + (w3 ** 2).sum() / 2
                if fixed:
                    cost = softmax_loss(model(xb), yb).mean() + 0.01 * l2reg
                else:
                    cost = -(yb * torch.log(model(xb))).sum(dim=1).mean() + 0.01 * l2reg
                cost.backward()
                run.batch()
                optimizer.step()
