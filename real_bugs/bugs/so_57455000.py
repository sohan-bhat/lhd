"""Accuracy on test set does not increase

library  TensorFlow 1, rebuilt in PyTorch
symptom  the loss is nan and the accuracy on the test images is 0.01, still after 1,679 epochs
kind     loss
defect   the loss takes the log of a softmax output, and such an output can be exactly 0
fix      the small number 1e-16 is added before the log
data     same, 20,000 CIFAR-100 images in gray, with a learning rate of 0.5 that the author also tried
"""
from realbugs.kit import *


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(1024, 100)
        nn.init.normal_(self.linear.weight)
        nn.init.normal_(self.linear.bias)

    def forward(self, x):
        return torch.softmax(self.linear(x), dim=1)


def rgb2gray(x):
    """The gray values of skimage, from 0 to 1."""
    return x.reshape(-1, 1024, 3) @ np.array([0.2125, 0.7154, 0.0721], dtype=np.float32) / 255


def program(fixed, run):
    (x, y), (xv, yv) = images("cifar100", 20000, 10000)
    x, xv, y = rgb2gray(x), rgb2gray(xv), one_hot(y, 100)
    net = Net()
    # 10,000 steps with a rate of 0.5 move the weights as far as the 5,000,000 steps with 0.001 in the post.
    optimizer = torch.optim.SGD(net.parameters(), lr=0.5)
    epsilon = 1e-16 if fixed else 0
    run.watch(net, xv, lambda: accuracy(output(net, xv), yv))
    for epoch in run.epochs(10):
        for _ in range(5):
            for xb, yb in minibatches(x, y, 100):
                loss = -(yb * torch.log(net(xb) + epsilon)).mean()
                optimizer.zero_grad()
                loss.backward()
                run.batch()
                optimizer.step()
