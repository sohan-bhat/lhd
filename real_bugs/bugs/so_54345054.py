"""RBF-Neural net can't classify MNIST dataset

library  TensorFlow 1, rebuilt in PyTorch
symptom  the network does not learn and always predicts a single class
kind     input scale
defect   raw pixels from 0 to 255 give distances so large that every radial unit outputs 0
fix      pixels scaled to the range from 0 to 1
data     same, MNIST with 15,000 training images, one image in each step
scale    200 prototypes instead of 1,000
"""
from realbugs.kit import *


class RBF_NN(nn.Module):
    def __init__(self, prototypes):
        super().__init__()
        self.prototypes = nn.Parameter(prototypes.clone())
        self.s = nn.Parameter(torch.rand(len(prototypes)))
        self.out = nn.Linear(len(prototypes), 10)
        nn.init.uniform_(self.out.weight, 0, 1)
        nn.init.constant_(self.out.bias, 0.1)

    def forward(self, x):
        r = ((self.prototypes - x[:, None]) ** 2).sum(2)
        return self.out(torch.exp(-r / (2 * self.s ** 2)))


def program(fixed, run):
    (x, y), (xv, yv) = images("mnist", 15000, 400)
    x, xv = [torch.tensor(a.reshape(-1, 784)).float() for a in (x, xv)]
    if fixed:
        x, xv = x / 255, xv / 255
    y = torch.tensor(y).long()
    model = RBF_NN(x[torch.randint(len(x), (200,))])
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    run.watch(model, xv, lambda: accuracy(output(model, xv, size=100), yv))
    for epoch in run.epochs(15):  # one pass in all, as in the post
        for i in range((epoch - 1) * 1000, epoch * 1000):
            loss = F.cross_entropy(model(x[i:i + 1]), y[i:i + 1])
            optimizer.zero_grad()
            loss.backward()
            run.batch()
            optimizer.step()
