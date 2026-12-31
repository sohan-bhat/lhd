"""My image classification model written in tensorflow don't learn

library  Keras, rebuilt in PyTorch
symptom  accuracy moves around 50%, and every prediction is the class without a mask
kind     last activation
defect   a softmax on a single output with categorical_crossentropy for two classes
fix      a sigmoid output with binary_crossentropy
data     stand-in, 400 generated gray faces with raw pixels, half of the faces with a mask
scale    images of 32x32 in place of 150x150
"""
from realbugs.kit import *


class Network(nn.Module):
    def __init__(self, fixed):
        super().__init__()
        self.fixed = fixed
        self.dense1 = nn.Linear(32, 32)
        self.dense2 = nn.Linear(32 * 32, 128)
        self.dense3 = nn.Linear(128, 128)
        self.dense4 = nn.Linear(128, 1)
        for layer in list(self.children()):
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, x):
        x = F.relu(self.dense1(x)).flatten(1)
        x = F.dropout(F.relu(self.dense2(x)), 0.2, self.training)
        self.logits = self.dense4(F.relu(self.dense3(x)))
        return torch.sigmoid(self.logits) if self.fixed else F.softmax(self.logits, dim=1)


def faces(count=800):
    rng = np.random.default_rng(0)
    y = np.arange(count) % 2
    row, column = np.mgrid[-1:1:32j, -1:1:32j]
    row, column = row - rng.uniform(-0.1, 0.1, (count, 1, 1)), column - rng.uniform(-0.1, 0.1, (count, 1, 1))
    face = (row / 0.85) ** 2 + (column / 0.65) ** 2 < 1
    eyes = ((np.abs(column) - 0.27) / 0.12) ** 2 + ((row + 0.25) / 0.07) ** 2 < 1
    mouth = (column / 0.22) ** 2 + ((row - 0.4) / 0.06) ** 2 < 1
    mask = face & (row > 0) & (y.reshape(-1, 1, 1) == 1)
    wall, skin, cloth = [rng.uniform(low, low + 50, (count, 1, 1)) for low in (20, 90, 190)]
    x = np.where(mask, cloth, np.where(eyes | mouth, 40, np.where(face, skin, wall)))
    return (x + rng.normal(0, 8, x.shape)).clip(0, 255), y.reshape(-1, 1).astype(np.float32)


def program(fixed, run):
    (x, y), (xv, yv) = split(*faces(), 0.5)
    model = Network(fixed)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, eps=1e-7)
    run.watch(model, xv, lambda: binary_accuracy(output(model, xv), yv))
    for epoch in run.epochs(15):
        for _ in range(2):
            for xb, yb in minibatches(x, y, 2):
                optimizer.zero_grad()
                p = model(xb)
                if fixed:
                    loss = F.binary_cross_entropy_with_logits(model.logits, yb)
                else:
                    # In TensorFlow the gradient of this loss for the logits is the softmax minus the label.
                    loss = ((p.detach() - yb) * model.logits).mean()
                loss.backward()
                run.batch()
                optimizer.step()
