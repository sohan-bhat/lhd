"""nan on loss function tensorflow

library  TensorFlow 1, rebuilt in PyTorch
symptom  the loss and the predictions are only NaN
kind     loss
defect   the loss takes the log of a sigmoid written by hand, which is exactly 0 or 1 for large values
fix      sigmoid_cross_entropy_with_logits on the values before the sigmoid
data     stand-in, 1,000 generated rows with 910 raw columns of up to about 1,500 in size
"""
from realbugs.kit import *


def program(fixed, run):
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, (2000, 1))
    x = rng.normal(0, 500, (2000, 910)) + (2 * y - 1) * rng.normal(0, 50, 910)
    xv, yv = x[1000:], y[1000:]
    x, y_ = torch.tensor(x[:1000], dtype=torch.float32), torch.tensor(y[:1000], dtype=torch.float32)
    model = nn.Sequential(nn.Linear(910, 100), nn.ReLU(), nn.Linear(100, 1))
    for layer, bias in ((model[0], 0.1), (model[2], 0.0)):
        nn.init.trunc_normal_(layer.weight, std=0.1, a=-0.2, b=0.2)
        nn.init.constant_(layer.bias, bias)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    run.watch(model, xv, lambda: binary_accuracy(output(model, xv), yv, cut=0))
    for epoch in run.epochs(10):
        for i in range(5):
            z2 = model(x)
            if fixed:
                loss = F.binary_cross_entropy_with_logits(z2, y_)
            else:
                y = 1 / (1.0 + torch.exp(-z2))
                loss = torch.mean(-(y_ * torch.log(y) + (1 - y_) * torch.log(1 - y)))
            optimizer.zero_grad()
            loss.backward()
            run.batch()
            optimizer.step()
