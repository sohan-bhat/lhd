"""Why is there a problem when loading saved weights on a model

library  Keras, rebuilt in PyTorch
symptom  the loss of the second training stays at 14.50 and the accuracy at 0.10 for 10 epochs
kind     optimizer
defect   the start weights are loaded again, but Adam keeps the state of the first training
fix      the network is compiled again before the second training, which gives a new optimizer
data     same, MNIST with raw pixels and 8,000 training rows
"""
from realbugs.kit import *


class Classifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.hidden = nn.ModuleList([nn.Linear(inputs, 50) for inputs in (784, 50, 50, 50)])
        self.out = nn.Linear(50, 10)
        for layer in (*self.hidden, self.out):
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, x):
        for layer in self.hidden:
            x = torch.relu(layer(x))
        return keras.activations.softmax(self.out(x))


def fit(model, optimizer, x, y, record):
    """One epoch of training."""
    for xb, yb in minibatches(x, y, 20):
        optimizer.zero_grad()
        loss = keras.losses.categorical_crossentropy(yb, model(xb)).mean()
        loss.backward()
        record()
        optimizer.step()


def program(fixed, run):
    (x, y), (xv, yv) = images("mnist", 8000, 1000)
    x, xv, y = x.reshape(-1, 784), xv.reshape(-1, 784), one_hot(y, 10)
    model = Classifier()
    start = {name: p.clone() for name, p in model.state_dict().items()}
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, eps=1e-7)
    for epoch in range(10):  # the first training, which works in the post
        fit(model, optimizer, x, y, lambda: None)
    model.load_state_dict(start)
    if fixed:
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001, eps=1e-7)
    run.watch(model, xv, lambda: accuracy(output(model, xv), yv))
    for epoch in run.epochs(10):
        fit(model, optimizer, x, y, run.batch)
