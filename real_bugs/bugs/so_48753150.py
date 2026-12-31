"""Adding second hidden layer in Tensorflow breaks loss calculation

library  TensorFlow 1, rebuilt in PyTorch
symptom  the loss is 2133 at step 0 and nan at step 400, and the test accuracy is 10.0 percent
kind     learning rate
defect   a learning rate of 0.5 for start weights with a standard deviation of 1
fix      a learning rate of 0.05
data     stand-in, 10,000 images of MNIST with pixels from -0.5 to 0.5 in place of the letters of notMNIST
scale    hidden layers of 512 and 64 units instead of 1024 and 128
"""
from realbugs.kit import *


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.hidden_1 = nn.Linear(784, 512)
        self.hidden_2 = nn.Linear(512, 64)
        self.linear = nn.Linear(64, 10)
        for layer in (self.hidden_1, self.hidden_2, self.linear):
            nn.init.trunc_normal_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, x):
        y1 = torch.relu(self.hidden_1(x))
        y2 = torch.relu(self.hidden_2(y1))
        return self.linear(y2)


def program(fixed, run):
    (x, y), (xv, yv) = images("mnist", 10000, 1000)
    x, xv = [torch.tensor(a.reshape(-1, 784)).float() / 255 - 0.5 for a in (x, xv)]
    y = torch.tensor(y).long()
    model = Net()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05 if fixed else 0.5)
    step = 0
    run.watch(model, xv, lambda: accuracy(output(model, xv), yv))
    for epoch in run.epochs(10):
        for _ in range(200):
            offset = (step * 128) % (len(y) - 128)
            loss = F.cross_entropy(model(x[offset:offset + 128]), y[offset:offset + 128])
            optimizer.zero_grad()
            loss.backward()
            run.batch()
            optimizer.step()
            step += 1
