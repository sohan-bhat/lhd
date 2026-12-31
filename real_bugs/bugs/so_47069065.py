"""How to increase Tensorflow Prediction accuracy

library  TensorFlow 1, rebuilt in PyTorch
symptom  the accuracy is only about 25 percent, but a notebook for the same digits gets 88 percent
kind     start weights
defect   start weights with a deviation of 1, and a learning rate of only 0.000001 with a decay
fix      start weights with a deviation of 0.1 and a higher learning rate, here 0.00001
data     stand-in, MNIST digits in a light color on a darker color, as raw 32x32x3 images, with 1,200 steps
"""
from realbugs.kit import *


def house_numbers(x, seed):
    rng = np.random.default_rng(seed)
    ink = np.pad(x / 255, ((0, 0), (2, 2), (2, 2)))[:, None]
    light, dark = rng.uniform(150, 255, (len(x), 3, 1, 1)), rng.uniform(0, 80, (len(x), 3, 1, 1))
    return torch.tensor(ink * light + (1 - ink) * dark).float()


class Net(nn.Module):
    def __init__(self, std):
        super().__init__()
        self.layer1 = nn.Conv2d(3, 16, 3, padding=1)
        self.layer2 = nn.Conv2d(16, 32, 3, padding=1, bias=False)
        self.layer3 = nn.Conv2d(32, 64, 2, bias=False)
        self.layer4 = nn.Linear(1024, 10)
        self.layer5 = nn.Linear(10, 10)
        self.dropout = nn.Dropout(0.4)
        self.layer2_biases, self.layer3_biases = nn.Parameter(torch.zeros(32)), nn.Parameter(torch.zeros(64))
        for layer in (self.layer1, self.layer2, self.layer3, self.layer4, self.layer5):
            nn.init.trunc_normal_(layer.weight, std=std, a=-2 * std, b=2 * std)
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.layer1(x)), 2)
        x = F.max_pool2d(F.relu(self.layer2(x)) + self.layer2_biases.view(-1, 1, 1), 2)
        x = F.max_pool2d(F.relu(self.layer3(F.pad(x, (0, 1, 0, 1)))) + self.layer3_biases.view(-1, 1, 1), 2)
        x = F.relu(self.layer4(x.flatten(1)))
        return self.layer5(self.dropout(x))


def program(fixed, run):
    (x, y), (xv, yv) = images("mnist", 2000, 500)
    x, xv, y = house_numbers(x, 0), house_numbers(xv, 1), torch.tensor(y).long()
    model = Net(0.1 if fixed else 1.0)
    optimizer = torch.optim.SGD(model.parameters(), lr=1e-5 if fixed else 1e-6)
    decay = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 0.96 ** (step / 4000))
    weights = [p for p in model.parameters() if p.dim() > 1]
    run.watch(model, xv, lambda: accuracy(output(model, xv), yv))
    for epoch in run.epochs(12):
        for step in range((epoch - 1) * 100, epoch * 100):
            offset = step * 32 % (len(x) - 32)
            loss = F.cross_entropy(model(x[offset:offset + 32]), y[offset:offset + 32])
            loss = loss + 0.01 * sum(w.pow(2).sum() / 2 for w in weights)
            optimizer.zero_grad()
            loss.backward()
            run.batch()
            optimizer.step()
            decay.step()
