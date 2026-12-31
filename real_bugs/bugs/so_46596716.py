"""why my dnn dosen't works?

library  TensorFlow 1, rebuilt in PyTorch
symptom  the accuracy is 10 percent, while the tutorial has 92 percent
kind     loss
defect   the loss takes the output of the first layer, and all four hidden layers have a softmax
fix      the last layer in the loss, sigmoid in the hidden layers, zero biases, rate 0.3, batch 128, more steps
data     same, 10,000 MNIST images from 0 to 1, with 1,005 steps for the bug and 3,000 of 10,000 for the fix
"""
from realbugs.kit import *


class Net(nn.Module):
    def __init__(self, fixed):
        super().__init__()
        self.w1 = nn.Linear(784, 10)
        self.w2 = nn.Linear(10, 100)
        self.w3 = nn.Linear(100, 100)
        self.w4 = nn.Linear(100, 100)
        self.w5 = nn.Linear(100, 10)
        self.hidden = nn.Sigmoid() if fixed else nn.Softmax(dim=1)
        for layer in (self.w1, self.w2, self.w3, self.w4, self.w5):
            nn.init.normal_(layer.weight)
            nn.init.normal_(layer.bias, std=0 if fixed else 1)

    def forward(self, x):
        layer_1 = self.hidden(self.w1(x))
        layer_2 = self.hidden(self.w2(layer_1))
        layer_3 = self.hidden(self.w3(layer_2))
        layer_4 = self.hidden(self.w4(layer_3))
        layer_5 = torch.softmax(self.w5(layer_4), dim=1)
        return layer_5, layer_1


def program(fixed, run):
    (x, y), (xv, yv) = images("mnist", 10000, 1000)
    x, xv = [torch.tensor(a.reshape(-1, 784)).float() / 255 for a in (x, xv)]
    y = torch.tensor(one_hot(y, 10))
    model = Net(fixed)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.3 if fixed else 0.5)
    batch, steps = (128, 200) if fixed else (100, 67)
    run.watch(model, xv, lambda: accuracy(output(model, xv), yv))
    for epoch in run.epochs(15):
        for _ in range(steps):
            rows = torch.randperm(len(x))[:batch]
            optimizer.zero_grad()
            layer_5, layer_1 = model(x[rows])
            loss = -(y[rows] * torch.log(layer_5 if fixed else layer_1)).sum(dim=1).mean()
            loss.backward()
            run.batch()
            optimizer.step()
