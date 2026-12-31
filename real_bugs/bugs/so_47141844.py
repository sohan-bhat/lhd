"""Convolutional Neural Network : Issue with training, why do the biases arrays evolve through training but not the weight matrices?

library  TensorFlow 1, rebuilt in PyTorch
symptom  the validation accuracy stays around 0.1, and TensorBoard shows changes only in the biases
kind     start weights
defect   start weights with a deviation of 100, a relu on the last layer, and dropout
fix      a deviation of 0.1, no relu on the last layer, and no dropout
data     stand-in, 2,000 images of Fashion-MNIST from -0.5 to 0.5 for the letters of notMNIST
"""
from realbugs.kit import *


class Net(nn.Module):
    def __init__(self, fixed):
        super().__init__()
        self.fixed = fixed
        std = 0.1 if fixed else 100
        self.conv1 = nn.Conv2d(1, 16, 5, stride=2)
        self.conv2 = nn.Conv2d(16, 16, 5, stride=2, padding=2)
        self.fc1 = nn.Linear(2 * 2 * 16, 64)
        self.fc2 = nn.Linear(64, 10)
        nn.init.trunc_normal_(self.conv1.weight, std=std, a=-2 * std, b=2 * std)
        nn.init.zeros_(self.conv1.bias)
        for layer in (self.conv2, self.fc1, self.fc2):
            nn.init.normal_(layer.weight, std=std)
            nn.init.ones_(layer.bias)

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.conv1(F.pad(x, (1, 2, 1, 2)))), 2)
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)
        if not self.fixed:
            x = F.dropout(x, 0.5)  # also active for the validation images, as in the post
        x = F.relu(self.fc1(x.flatten(1)))
        x = self.fc2(x)
        return x if self.fixed else F.relu(x)


def program(fixed, run):
    (x, y), (xv, yv) = images("fashion_mnist", 2000, 1000)
    x, xv = [(a[:, None].astype(np.float32) - 127.5) / 255 for a in (x, xv)]
    x, y = torch.tensor(x), torch.tensor(y).long()
    # The post draws the learning rate, the batch size and the dropout at random, so each has the middle of the range.
    net, batch_size = Net(fixed), 50
    optimizer = torch.optim.Adam(net.parameters(), lr=0.01)
    decay = torch.optim.lr_scheduler.StepLR(optimizer, 100, 0.96)
    run.watch(net, xv, lambda: accuracy(output(net, xv), yv))
    step = 0
    for epoch in run.epochs(15):
        for _ in range(67):
            offset = step * batch_size % (len(y) - batch_size)
            optimizer.zero_grad()
            loss = F.cross_entropy(net(x[offset:offset + batch_size]), y[offset:offset + batch_size])
            loss.backward()
            run.batch()
            optimizer.step()
            decay.step()
            step += 1
