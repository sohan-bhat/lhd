"""tensorflow mnist example with my own get_next_minibatch

library  TensorFlow 1, rebuilt in PyTorch
symptom  the accuracy is usually 50 percent, while the example of TensorFlow gets around 90 percent
kind     input scale
defect   raw pixels from 0 to 255 from the csv files
fix      normalized pixels, here divided by 255
data     same, 10,000 MNIST images with the 1,000 steps of the post
"""
from realbugs.kit import *


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = nn.Linear(784, 10)
        nn.init.trunc_normal_(self.layer.weight, std=0.1, a=-0.2, b=0.2)
        nn.init.zeros_(self.layer.bias)

    def forward(self, x):
        return torch.softmax(self.layer(x), dim=1)


def program(fixed, run):
    (x, y), (xv, yv) = images("mnist", 10000, 1000)
    x, xv = [a.reshape(-1, 784).astype(np.float32) / (255 if fixed else 1) for a in (x, xv)]
    y = one_hot(y, 10)
    model = Net()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
    run.watch(model, xv, lambda: accuracy(output(model, xv), yv))
    for epoch in run.epochs(10):
        for _ in range(10):
            for xb, yb in minibatches(x, y, 1000):
                optimizer.zero_grad()
                cross_entropy = softmax_loss(model(xb), yb).mean()  # a second softmax, as in the post
                cross_entropy.backward()
                run.batch()
                optimizer.step()
