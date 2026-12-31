"""Neural Network Using Tensorflow has Cost Stuck

library  TensorFlow 1, rebuilt in PyTorch
symptom  the cost stays at 34.974 from epoch 2 to epoch 10, and the accuracy is 0.101
kind     loss
defect   a cross-entropy by hand on a clipped softmax output, with SGD and a learning rate of 0.5
fix      no softmax on the last layer, softmax_cross_entropy_with_logits, and Adam with 0.001
data     same, 7,500 MNIST images with pixels from 0 to 1, with 1,500 steps instead of 5,500
"""
from realbugs.kit import *


class Net(nn.Module):
    def __init__(self, fixed):
        super().__init__()
        self.fixed = fixed
        self.layer1 = nn.Linear(784, 500)
        self.layer2 = nn.Linear(500, 100)
        self.output_layer = nn.Linear(100, 10)
        for p in self.parameters():
            nn.init.normal_(p)

    def forward(self, x):
        x = torch.relu(self.layer1(x))
        x = torch.relu(self.layer2(x))
        x = self.output_layer(x)
        return x if self.fixed else torch.softmax(x, dim=1)


def program(fixed, run):
    (x, y), (xv, yv) = images("mnist", 7500, 1000)
    x, xv, y = x.reshape(-1, 784) / 255, xv.reshape(-1, 784) / 255, one_hot(y, 10)
    model = Net(fixed)
    if fixed:
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    else:
        optimizer = torch.optim.SGD(model.parameters(), lr=0.5)
    run.watch(model, xv, lambda: accuracy(output(model, xv), yv))
    for epoch in run.epochs(10):
        for _ in range(2):
            for xb, yb in minibatches(x, y, 100):
                optimizer.zero_grad()
                if fixed:
                    cost = softmax_loss(model(xb), yb).mean()
                else:
                    p = torch.clamp(model(xb), 1e-10, 0.9999999)
                    cost = -(yb * torch.log(p) + (1 - yb) * torch.log(1 - p)).sum(dim=1).mean()
                cost.backward()
                run.batch()
                optimizer.step()
