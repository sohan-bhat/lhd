"""Tensorflow can't reconcile manually created model with the one using layers api

library  TensorFlow 1, rebuilt in PyTorch
symptom  accuracy of 11 percent, against 97 percent for the same network from the layers API
kind     start weights
defect   all three weight matrices start at zero
fix      Glorot uniform start weights, which are the default of the layers API
data     same, 10,000 rows of MNIST and the 1,000 steps of the post
"""
from realbugs.kit import *


class Net(nn.Module):
    def __init__(self, fixed):
        super().__init__()
        self.l1, self.l2, self.l3 = nn.Linear(784, 512), nn.Linear(512, 512), nn.Linear(512, 10)
        for layer in (self.l1, self.l2, self.l3):
            nn.init.zeros_(layer.bias)
            if fixed:
                nn.init.xavier_uniform_(layer.weight)
            else:
                nn.init.zeros_(layer.weight)

    def forward(self, x):
        return torch.softmax(self.l3(torch.relu(self.l2(torch.relu(self.l1(x))))), dim=1)


def program(fixed, run):
    (x, y), (xv, yv) = images("mnist", 10000, 2000)
    x, xv = [a.reshape(-1, 784).astype(np.float32) / 255 for a in (x, xv)]
    model = Net(fixed)
    # TensorFlow adds 1e-10 below the square root, which is 1e-5 outside.
    optimizer = torch.optim.RMSprop(model.parameters(), lr=0.001, alpha=0.9, eps=1e-5)
    for p in model.parameters():
        optimizer.state[p] = {"step": 0, "square_avg": torch.ones_like(p)}  # TensorFlow 1 starts from one
    run.watch(model, xv, lambda: accuracy(output(model, xv), yv))
    for epoch in run.epochs(10):
        for xb, yb in minibatches(x, y, 100):
            optimizer.zero_grad()
            # The post gives the softmax to a loss with a softmax of its own, also in the version that works.
            loss = F.cross_entropy(model(xb), yb)
            loss.backward()
            run.batch()
            optimizer.step()
