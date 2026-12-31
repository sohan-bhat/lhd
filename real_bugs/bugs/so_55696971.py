"""Neural Network after first epoch generates NaN values as output, loss

library  TensorFlow 1, rebuilt in PyTorch
symptom  the loss is infinite after the first epoch and NaN after the second
kind     input scale
defect   raw inputs of up to 1.4 million, so the gradients and the loss explode
fix      inputs and targets normalized to a mean of 0 and a deviation of 1
data     same, whole numbers up to 1.4 million and a tenth of each number, with 3,000 steps instead of 20
scale    all units and columns divided by 16
"""
from realbugs.kit import *


class Scale(nn.Module):
    """batch_normalization of the post, which runs with training=False and only scales and shifts."""

    def __init__(self, units):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(units))
        self.beta = nn.Parameter(torch.zeros(units))

    def forward(self, x):
        return self.gamma * x / math.sqrt(1.001) + self.beta


def program(fixed, run):
    x = np.arange(0, 1427456, 16).reshape(1394, 64)
    x, y = x.astype(np.float32), (x // 10).astype(np.float32)
    mean, size = (x[:1000].mean(), x[:1000].std()) if fixed else (0, 1)
    mean_y, size_y = (y[:1000].mean(), y[:1000].std()) if fixed else (0, 1)
    x, targets = (x - mean) / size, (y - mean_y) / size_y
    parts, inputs = [], 64
    for units in (64, 312, 156, 64):
        parts += [nn.Linear(inputs, units), nn.ReLU(), Scale(units)]
        inputs = units
    model = nn.Sequential(*parts, nn.Linear(inputs, 64))
    for layer in model:
        if isinstance(layer, nn.Linear):
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.001)
    run.watch(model, x[1000:], lambda: minus_error(output(model, x[1000:]) * size_y + mean_y, y[1000:]))
    for epoch in run.epochs(15):
        for _ in range(10):
            for xb, yb in minibatches(x[:1000], targets[:1000], 50, shuffle=False):
                optimizer.zero_grad()
                loss = F.mse_loss(model(xb), yb)
                loss.backward()
                run.batch()
                optimizer.step()
