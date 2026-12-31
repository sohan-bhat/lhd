"""Deep Neural Network Not Learning Anything

library  Keras, rebuilt in PyTorch
symptom  the loss stays at 9.3856 and all predictions are 1
kind     last activation
defect   a softmax on a single output for two classes
fix      a sigmoid output
data     stand-in, 801 rows with 12 standardized columns, 38 percent in class 1, and classes far apart
"""
from realbugs.kit import *


def passengers(rng, count):
    """Every column has a correlation of 0.8 or minus 0.8 with the class."""
    y = (rng.random(count) < 0.3845).astype(int)
    side = np.tile([0.8, -0.8], 6) * (y[:, None] - 0.3845) / 0.4865
    return (side + 0.6 * rng.normal(size=(count, 12))).astype(np.float32), y


def program(fixed, run):
    rng = np.random.default_rng(0)
    (x, y), (xv, yv) = passengers(rng, 801), passengers(rng, 500)
    parts, inputs = [nn.Linear(12, 32), nn.ReLU()], 32
    for i in range(4):
        parts += [nn.Linear(inputs, 2 ** (5 + i)), nn.ReLU(), nn.Dropout(0.5)]
        inputs = 2 ** (5 + i)
    model = nn.Sequential(*parts, nn.Linear(inputs, 1), nn.Sigmoid() if fixed else nn.Softmax(dim=1))
    for layer in model:
        if isinstance(layer, nn.Linear):
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.1, eps=1e-7)
    run.watch(model, xv, lambda: binary_accuracy(output(model, xv), yv))
    for epoch in run.epochs(20):
        for xb, yb in minibatches(x, y.reshape(-1, 1).astype(np.float32), 32):
            optimizer.zero_grad()
            if fixed:  # TensorFlow computes the loss of a sigmoid output from the input of the sigmoid
                loss = F.binary_cross_entropy_with_logits(model[:-1](xb), yb)
            else:
                loss = F.binary_cross_entropy(model(xb).clamp(1e-7, 1 - 1e-7), yb)
            loss.backward()
            run.batch()
            optimizer.step()
