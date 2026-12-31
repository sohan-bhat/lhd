"""Understanding when to and when not to use Softmax as output layer activation

library  Keras, rebuilt in PyTorch
symptom  validation accuracy is stuck on 0.5 for all epochs, and training accuracy is stuck at 0.813
kind     loss
defect   the loss is told to expect logits, but the last layer has a softmax
fix      from_logits is set to False
data     stand-in, 5,216 generated gray chest pictures with raw pixels and 74% of class pneumonia
scale    images of 32x32 in place of 100x100
"""
from realbugs.kit import *


class Network(nn.Module):
    def __init__(self):
        super().__init__()
        self.hidden = nn.Linear(32 * 32, 256)
        self.out = nn.Linear(256, 2)
        for layer in (self.hidden, self.out):
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, x):
        self.logits = self.out(F.selu(self.hidden(x.flatten(1))))
        return F.softmax(self.logits, dim=1)


def chests(rng, count, share):
    row, column = np.mgrid[-1:1:32j, -1:1:32j]
    chest = (row / 1.1) ** 2 + (column / 0.9) ** 2 < 1
    lungs = ((np.abs(column) - 0.42) / 0.3) ** 2 + (row / 0.7) ** 2 < 1
    y = (rng.random(count) < share).astype(int)
    height, side = rng.uniform(-0.4, 0.4, (count, 1, 1)), rng.choice([-0.42, 0.42], (count, 1, 1))
    cloud = np.exp(-((row - height) ** 2 + (column - side) ** 2) / 0.1) * y.reshape(-1, 1, 1)
    light = rng.normal(0, 12, (count, 1, 1)) + rng.normal(0, 12, (count, 32, 32))
    return (chest * (150 - 100 * lungs + 80 * cloud + light)).clip(0, 255).astype(np.float32), y


def program(fixed, run):
    rng = np.random.default_rng(0)
    (x, y), (xv, yv) = chests(rng, 5216, 0.743), chests(rng, 1000, 0.5)
    model = Network()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, eps=1e-7)
    run.watch(model, xv, lambda: accuracy(output(model, xv), yv))
    for epoch in run.epochs(20):
        for xb, yb in minibatches(x, y, 32):
            optimizer.zero_grad()
            p = model(xb)
            # With from_logits=False, tf.keras takes the loss from the logits of the softmax.
            loss = F.cross_entropy(model.logits if fixed else p, yb)
            loss.backward()
            run.batch()
            optimizer.step()
