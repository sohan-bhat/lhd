"""PyTorch will not fit straight line to two data points

library  PyTorch
symptom  the network gives 56.7579 for every input after 100 steps
kind     learning rate
defect   a learning rate of 0.01 is too high and the model collapses, and 100 steps are too few
fix      a learning rate of 0.00001, 1,000 steps, and targets of shape (2, 1) as in the code of the answer
data     stand-in, two points of the line y = 4x with the mean target of the post
"""
from realbugs.kit import *


class Net(nn.Module):

    def __init__(self):
        super(Net, self).__init__()
        hidden1 = 3
        self.fc1 = nn.Linear(1, hidden1)
        self.fc3 = nn.Linear(hidden1, 1)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = self.fc3(x)
        return x


def program(fixed, run):
    inputs = torch.tensor([[8.0], [20.38]])
    target = 4 * inputs if fixed else (4 * inputs)[:, 0]  # the target column of the post has the shape (2)
    test_data = torch.arange(1, 21).float()[:, None]
    model = Net()
    criterion = nn.MSELoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=1e-5 if fixed else 0.01)
    run.watch(model, test_data, lambda: minus_error(output(model, test_data), 4 * test_data))
    for epoch in run.epochs(10):
        for step in range(100 if fixed else 10):
            optimizer.zero_grad()
            loss = criterion(model(inputs), target)
            loss.backward()
            run.batch()
            optimizer.step()
