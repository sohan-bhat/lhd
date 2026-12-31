"""Why i get a straight line from my neural network model, but the actual distribution should be a curve?

library  PyTorch
symptom  the fitted curve is always a straight line, and the loss stops at a large value
kind     input scale
defect   inputs from about 3,500 to 6,500 and targets up to about 25,000 with no scaling
fix      inputs and targets scaled to a range near -1 to 1, and a learning rate of 0.0003
data     stand-in, 400 noisy points of a Gauss curve in the units of the post, 3,000 steps for 5,000
"""
from realbugs.kit import *


class Net(torch.nn.Module):
    def __init__(self, n_feature, n_hidden1, n_hidden2, n_output):
        super(Net, self).__init__()
        self.hidden1 = torch.nn.Linear(n_feature, n_hidden1)
        self.hidden2 = torch.nn.Linear(n_hidden1, n_hidden2)
        self.predict = torch.nn.Linear(n_hidden2, n_output)

    def forward(self, x):
        x = F.relu(self.hidden1(x))
        x = F.relu(self.hidden2(x))
        x = self.predict(x)
        return x


def program(fixed, run):
    rng = np.random.default_rng(0)
    x = rng.uniform(3500, 6500, (500, 1))
    y = 25000 * np.exp(-((x - 5000) / 500) ** 2 / 2) + rng.normal(size=x.shape) * 500
    (x, y), (xv, yv) = split(x, y, 0.2)
    size = 50000 if fixed else 1
    if fixed:
        x, y, xv = (x - 5000) / 1500, y / size, (xv - 5000) / 1500
    train_x, train_y = torch.tensor(x), torch.tensor(y)
    net = Net(n_feature=1, n_hidden1=200, n_hidden2=100, n_output=1)
    optimizer = torch.optim.Adam(net.parameters(), lr=0.0003 if fixed else 0.00005)
    run.watch(net, xv, lambda: minus_error(output(net, xv) * size, yv))
    for epoch in run.epochs(15):
        for t in range(200):
            loss = F.mse_loss(net(train_x), train_y)
            optimizer.zero_grad()
            loss.backward()
            run.batch()
            optimizer.step()
