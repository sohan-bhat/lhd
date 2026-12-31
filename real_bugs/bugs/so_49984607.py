"""MNIST - Vanilla Neural Network - Why Cost Function is Increasing?

library  TensorFlow 1, rebuilt in PyTorch
symptom  the cost gets larger during the training, and a lower learning rate helps very little
kind     loss
defect   the images are on axis 1, so the softmax of the loss runs over the images and not over the classes
fix      the images on axis 0, so the softmax runs over the ten classes of each image
data     same, 10,000 MNIST images with pixels from 0 to 1, with 40 passes instead of 20 over 55,000 images
"""
from realbugs.kit import *


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.w1 = nn.Linear(784, 10)
        self.w2 = nn.Linear(10, 10)
        for layer in (self.w1, self.w2):
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, x):
        return self.w2(torch.relu(self.w1(x)))


def program(fixed, run):
    (x, y), (xv, yv) = images("mnist", 10000, 1000)
    x, xv, y = x.reshape(-1, 784) / 255, xv.reshape(-1, 784) / 255, one_hot(y, 10)
    model = Net()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    run.watch(model, xv, lambda: accuracy(output(model, xv), yv))
    for epoch in run.epochs(20):
        for _ in range(2):
            for xb, yb in minibatches(x, y, 64):
                optimizer.zero_grad()
                z = model(xb)
                cost = softmax_loss(z, yb).mean() if fixed else softmax_loss(z.T, yb.T).mean()
                cost.backward()
                run.batch()
                optimizer.step()
