"""Why the neural network is not learning?

library  Keras, rebuilt in PyTorch
symptom  the network learns nothing after 20 epochs with every optimizer and learning rate
kind     loss
defect   categorical_crossentropy with a single sigmoid output and labels of 0 and 1
fix      the mean squared error as the loss
data     same, make_classification of scikit-learn with 10,000 training rows and the 12,500 steps of the post
"""
from sklearn.datasets import make_classification

from realbugs.kit import *


class Network(nn.Module):
    def __init__(self):
        super().__init__()
        self.h0 = nn.Linear(2, 5)
        self.h1 = nn.Linear(5, 5)
        self.preds = nn.Linear(5, 1)
        for layer in (self.h0, self.h1, self.preds):
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, x):
        return torch.sigmoid(self.preds(F.relu(self.h1(F.relu(self.h0(x))))))


def categorical_crossentropy(y, p):
    """The loss of Keras, which divides the outputs of a row by the sum of the row."""
    p = (p / p.sum(dim=1, keepdim=True)).clamp(1e-7, 1 - 1e-7)
    return -(y * torch.log(p)).sum(dim=1).mean()


def program(fixed, run):
    x, y = make_classification(n_samples=100000, n_features=2, n_redundant=0, n_informative=2, random_state=42)
    (x, y), (xv, yv) = split(x[:12500], y[:12500], 0.2)
    mean, deviation = x.mean(axis=0), x.std(axis=0)
    x, xv = (x - mean) / deviation, (xv - mean) / deviation
    model = Network()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0001, eps=1e-7)
    loss_function = F.mse_loss if fixed else lambda p, y: categorical_crossentropy(y, p)
    run.watch(model, xv, lambda: binary_accuracy(output(model, xv), yv))
    for epoch in run.epochs(20):
        for _ in range(8):
            for xb, yb in minibatches(x, y.reshape(-1, 1).astype(np.float32), 128):
                optimizer.zero_grad()
                loss = loss_function(model(xb), yb)
                loss.backward()
                run.batch()
                optimizer.step()
