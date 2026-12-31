"""Why is my RNN learning to classify all inputs as only 1 of 2 possible classifications?

library  TensorFlow 1, rebuilt in PyTorch
symptom  the network soon puts every sequence into one class, and learns only on very rare occasions
kind     learning rate
defect   a learning rate of 0.1, and a sigmoid before a loss that already has a sigmoid
fix      a learning rate of 0.01 and no sigmoid before the loss
data     same, the generator of the post with 3,000 of the 10,000 steps
"""
import random

from realbugs.kit import *


def generate(rng, count):
    data, labels = [], []
    for _ in range(count):
        kind = 1 if rng.random() < 0.5 else 0
        if kind == 1:
            temp = [rng.randint(0, 996)]
            for i in range(1, 5):
                temp.append(rng.randint(temp[i - 1] + 1, 996 + i))
        else:
            temp = [rng.randint(4, 1000)]
            for i in range(1, 5):
                temp.append(rng.randint(4 - i, temp[i - 1] - 1))
        data.append(temp)
        labels.append([kind])
    return torch.tensor(data, dtype=torch.float), torch.tensor(labels, dtype=torch.float)


class Net(nn.Module):
    def __init__(self, fixed):
        super().__init__()
        self.fixed = fixed
        self.cell = nn.Linear(5 + 16, 16)
        self.out = nn.Linear(16, 1)
        nn.init.xavier_uniform_(self.cell.weight)
        nn.init.zeros_(self.cell.bias)
        nn.init.normal_(self.out.weight)
        nn.init.normal_(self.out.bias)
        self.out.forward = lambda h: h @ (self.out.weight + self.out.bias).T  # the post adds b to W

    def forward(self, x):
        h = torch.tanh(self.cell(torch.cat([x, x.new_zeros(len(x), 16)], 1)))  # one step from a zero state
        z = self.out(h)
        return z if self.fixed else torch.sigmoid(z)


def program(fixed, run):
    xv, yv = generate(random.Random(0), 1000)
    model = Net(fixed)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01 if fixed else 0.1)
    run.watch(model, xv, lambda: binary_accuracy(output(model, xv), yv, cut=0 if fixed else 0.5))
    for epoch in run.epochs(15):
        for step in range(200):
            x, y = generate(random, 10)
            optimizer.zero_grad()
            loss = F.binary_cross_entropy_with_logits(model(x), y)
            loss.backward()
            run.batch()
            optimizer.step()
