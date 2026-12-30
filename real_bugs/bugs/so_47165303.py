"""tensorflow training on simple neural network does not improve accuracy

library  TensorFlow 1, rebuilt in PyTorch
symptom  accuracy stays at 0.000 on two training rows
kind     training loop
defect   the train step runs only once, so the network gets a single update
fix      the train step runs in a loop
data     stand-in, two rows with 68 inputs and 18 targets as described in the post
"""
from realbugs.kit import *


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.h1, self.h2, self.out = nn.Linear(68, 10), nn.Linear(10, 10), nn.Linear(10, 18)
        for p in self.parameters():
            nn.init.normal_(p)

    def forward(self, x):
        return F.softmax(self.out(F.relu(self.h2(F.relu(self.h1(x))))), dim=1)


def program(fixed, run):
    x, y = torch.zeros(2, 68), torch.zeros(2, 18)
    x[1, ::4] = 1
    y[:, :3] = torch.tensor([[0.3, 0.4, 0.3], [0.4, 0.3, 0.3]])
    net = Net()
    optimizer = torch.optim.Adam(net.parameters(), lr=0.1)
    run.watch(net, x, lambda: accuracy(output(net, x), y))
    for epoch in run.epochs(15):
        for step in range(20):
            optimizer.zero_grad()
            loss = F.mse_loss(net(x), y)
            loss.backward()
            run.batch()
            if fixed or (epoch == 1 and step == 0):
                optimizer.step()
