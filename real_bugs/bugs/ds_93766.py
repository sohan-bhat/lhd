"""why my pytorch liner regression failed?

library  PyTorch
symptom  the loss becomes nan after several rounds
kind     learning rate
defect   a learning rate of 0.02 with a momentum of 0.9 for raw inputs up to 100 and targets of about 7,500
fix      plain SGD with a learning rate of 0.00000001
data     same, the generator of the post
"""
from realbugs.kit import *


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.l1 = nn.Linear(100, 100)
        self.l2 = nn.Linear(100, 1)

    def forward(self, x):
        x = self.l1(x)
        x = self.l2(x)
        return x


def program(fixed, run):
    rng = np.random.RandomState(100)
    mlp = MLP()
    o = torch.optim.SGD(mlp.parameters(), lr=0.00000001 if fixed else 0.02, momentum=0 if fixed else 0.9)
    w = torch.tensor(rng.rand(100, 1) * 3).float()
    x = torch.tensor(rng.rand(100, 100) * 100).float()
    y = torch.mm(x, w) + 2
    test_x = torch.tensor(rng.rand(100, 100) * 10).float()
    test_y = torch.mm(test_x, w) + 2
    run.watch(mlp, test_x, lambda: minus_error(output(mlp, test_x), test_y))
    for epoch in run.epochs(10):
        for _ in range(10):
            op = mlp(x)
            o.zero_grad()
            loss = F.mse_loss(op, y)
            loss.backward()
            run.batch()
            o.step()
