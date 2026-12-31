"""GRU Loss decreased upto 0.9 but not further, PyTorch

library  PyTorch
symptom  the loss stays at 0.9593 with an accuracy of 0.9375 and does not fall to 0.2
kind     last activation
defect   a softmax in the network before cross_entropy, which already applies a log softmax
fix      the softmax is removed
data     same, the four sequences of the post, which are also used for the score
scale    all units between the embedding and the last layer divided by 4
"""
from realbugs.kit import *


class N(nn.Module):
    def __init__(self, fixed):
        super().__init__()
        self.fixed = fixed
        self.embed = nn.Embedding(5, 2)
        self.gru = nn.GRU(2, 128, 4, batch_first=True)
        self.bat = nn.BatchNorm1d(4)
        self.bat1 = nn.BatchNorm1d(4)
        self.bat2 = nn.BatchNorm1d(4)
        self.fc = nn.Linear(128, 25)
        self.fc1 = nn.Linear(25, 25)
        self.fc2 = nn.Linear(25, 5)

    def forward(self, x):
        x, _ = self.gru(self.embed(x))
        x = F.relu(self.fc(self.bat(x)))
        x = F.relu(self.fc1(self.bat1(x)))
        x = self.fc2(self.bat2(x))
        return x if self.fixed else F.softmax(x, dim=-1)


def program(fixed, run):
    inp = torch.tensor([[4, 3, 2, 1], [2, 3, 4, 1], [4, 1, 2, 3], [1, 2, 3, 4]])
    out = torch.tensor([[3, 2, 1, 4], [3, 2, 4, 1], [1, 2, 3, 4], [2, 3, 4, 1]]) - 1
    n = N(fixed)
    opt = torch.optim.Adam(n.parameters(), lr=0.0001)
    run.watch(n, inp, lambda: accuracy(output(n, inp), out))
    for epoch in run.epochs(15):
        for _ in range(200):
            o = n(inp)
            loss = F.cross_entropy(o.view(-1, 5), out.view(-1))
            loss.backward()
            run.batch()
            opt.step()
            opt.zero_grad()
