"""How to fit a small dataset with a perceptron model using Pytorch

library  PyTorch
symptom  the loss does not converge in 500 steps
kind     labels
defect   raw targets from 1.17 to 492 for 7 points, with a learning rate of 0.1 and only 500 steps
fix      the log of the targets, a learning rate of 0.01, and 50,000 steps, here cut to 15,000
data     same, the seven points of the post, which are also used for the score
"""
from realbugs.kit import *


class Net(nn.Module):
    def __init__(self, n_input, n_hidden, n_output):
        super().__init__()
        self.hidden1 = nn.Linear(n_input, n_hidden)
        self.hidden2 = nn.Linear(n_hidden, n_hidden)
        self.predict = nn.Linear(n_hidden, n_output)
        for p in self.parameters():
            nn.init.normal_(p)

    def forward(self, x):
        return self.predict(torch.sigmoid(self.hidden2(F.relu(self.hidden1(x)))))


def program(fixed, run):
    x = torch.tensor([500, 1000, 2000, 4000, 5000, 8000, 10000]).reshape(7, 1).float().log()
    y = torch.tensor([1.171467, 1.486507, 11.7738, 34.448421, 75.402871, 225.319848, 492.262426]).reshape(7, 1)
    target = y.log() if fixed else y
    net = Net(1, 10, 1)
    optimizer = torch.optim.SGD(net.parameters(), lr=0.01 if fixed else 0.1)
    run.watch(net, x, lambda: minus_error(np.exp(output(net, x)) if fixed else output(net, x), y))
    for epoch in run.epochs(10):
        for step in range(1500 if fixed else 50):
            loss = F.mse_loss(net(x), target)
            optimizer.zero_grad()
            loss.backward()
            run.batch()
            optimizer.step()
