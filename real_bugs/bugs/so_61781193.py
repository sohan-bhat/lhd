"""Training loss not changing at all (PyTorch)

library  PyTorch
symptom  the loss stays at 1.0986 for all ten epochs
kind     last activation
defect   a softmax in the network before CrossEntropyLoss, which already applies a log softmax
fix      raw outputs with no softmax
data     stand-in, 1,000 generated texts in three classes
scale    30 words in each text instead of 80, and all units divided by 4
"""
from realbugs.kit import *


class Net(nn.Module):
    def __init__(self, fixed):
        super().__init__()
        self.fixed = fixed
        self.embd = nn.Embedding(1001, 75)
        self.embd_dropout = nn.Dropout(0.3)
        self.lstm = nn.LSTM(input_size=75, hidden_size=25, batch_first=True)
        self.lin1 = nn.Linear(25, 256)
        self.lin2 = nn.Linear(256, 128)
        self.lin_dropout = nn.Dropout(0.8)
        self.lin3 = nn.Linear(128, 3)

    def forward(self, x):
        _, (h, _) = self.lstm(self.embd_dropout(self.embd(x)))
        h = F.relu(self.lin_dropout(self.lin1(h)))
        h = F.relu(self.lin_dropout(self.lin2(h)))
        h = self.lin3(h)
        if not self.fixed:
            h = F.softmax(h, dim=0)  # the post names no dim, and PyTorch then takes dim 0 for h with 3 dimensions
        return h.view(-1, 3)


def texts():
    """Texts of 30 words, where three of ten words come from the 100 words of the class."""
    rng = np.random.default_rng(0)
    y = rng.integers(0, 3, 1334)
    topic = rng.integers(1, 101, (1334, 30)) + 100 * y[:, None]
    return split(np.where(rng.random((1334, 30)) < 0.3, topic, rng.integers(301, 1001, (1334, 30))), y)


def program(fixed, run):
    (x, y), (xv, yv) = texts()
    model = Net(fixed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    run.watch(model, xv, lambda: accuracy(output(model, xv), yv))
    for epoch in run.epochs(10):
        for _ in range(8):
            for xb, yb in minibatches(x, y, 64):
                loss = F.cross_entropy(model(xb), yb)
                optimizer.zero_grad()
                loss.backward()
                run.batch()
                optimizer.step()
