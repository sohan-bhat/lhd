"""CNN for image classification overfits, apparently don't take the next batch

library  TensorFlow 1, rebuilt in PyTorch
symptom  the accuracy reaches 100 percent in less than 10 steps, and the network overfits
kind     data order
defect   the graph holds the first batch as a constant, so every step trains on the same 128 images
fix      placeholders that receive the next batch in every step
data     stand-in, 2,000 even and odd digits of MNIST with raw gray pixels
scale    images of 64x48 and not 1000x48
"""
from realbugs.kit import *


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 4, 10, stride=2)
        self.conv2 = nn.Conv2d(4, 64, 5, padding=2)
        self.dense = nn.Linear(64 * 7 * 5, 1024)
        self.logits = nn.Linear(1024, 2)
        for layer in self.children():
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, x):
        x = F.max_pool2d(torch.relu(self.conv1(x)), 2)
        x = F.max_pool2d(torch.relu(self.conv2(x)), 2)
        return self.logits(torch.relu(self.dense(x.flatten(1))))  # the dropout of the post is never switched on


def tall(x):
    x = x.reshape(-1, 28, 28).repeat(2, 1).repeat(2, 2)
    return np.pad(x, ((0, 0), (4, 4), (0, 0)))[:, None, :, 4:52].astype(np.float32)


def program(fixed, run):
    (x, y), (xv, yv) = images("mnist", 2000, 1000)
    x, y, xv, yv = torch.tensor(tall(x)), torch.tensor(y.reshape(-1) % 2).long(), tall(xv), yv.reshape(-1) % 2
    model = Net()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    run.watch(model, xv, lambda: accuracy(output(model, xv), yv))
    for epoch in run.epochs(10):
        for part in range(2):
            for xb, yb in minibatches(x, y, 128, shuffle=False):
                if not fixed:
                    xb, yb = x[:128], y[:128]
                optimizer.zero_grad()
                loss = F.cross_entropy(model(xb), yb)
                loss.backward()
                run.batch()
                optimizer.step()
