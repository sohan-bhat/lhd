"""Why is my neural network handwritten digital test set cross entropy correct, the output rate is always 10% correct compared to the label?

library  TensorFlow 1, rebuilt in PyTorch
symptom  the accuracy on the test set is always about 10 percent
kind     last activation
defect   a relu on the last layer in front of softmax_cross_entropy_with_logits
fix      no activation on the last layer
data     same, 10,000 MNIST images with pixels from 0 to 1, with 2,370 steps instead of 10,000
"""
from realbugs.kit import *


class Net(nn.Module):
    def __init__(self, fixed):
        super().__init__()
        self.fixed = fixed
        self.hidden1 = nn.Linear(784, 100)
        self.hidden2 = nn.Linear(100, 100)
        self.outputs = nn.Linear(100, 10)
        for layer in (self.hidden1, self.hidden2, self.outputs):
            nn.init.normal_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, x):
        x = torch.relu(self.hidden1(x))
        x = torch.relu(self.hidden2(x))
        x = self.outputs(x)
        return x if self.fixed else torch.relu(x)


def program(fixed, run):
    (x, y), (xv, yv) = images("mnist", 10000, 1000)
    x, xv = x.reshape(-1, 784) / 255, xv.reshape(-1, 784) / 255
    model = Net(fixed)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    run.watch(model, xv, lambda: accuracy(output(model, xv), yv))
    for epoch in run.epochs(15):
        for _ in range(2):
            for xb, yb in minibatches(x, y, 128):
                optimizer.zero_grad()
                loss = F.cross_entropy(model(xb), yb)
                loss.backward()
                run.batch()
                optimizer.step()
