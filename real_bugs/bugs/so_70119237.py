"""GCN model is not learning

library  TensorFlow 2, rebuilt in PyTorch
symptom  the loss moves between 3.9 and 6.4, and validation accuracy stays under 0.32 for 200 epochs
kind     network
defect   both dense layers are created inside the call, so every call starts from new random weights
fix      the dense layers are created once
data     stand-in, a generated citation graph with 1,433 word columns, 7 classes and 140 training nodes
scale    1,000 nodes in place of 2,708
"""
from realbugs.kit import *


def graph():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 7, 1000)
    near = y.reshape(-1, 1) == y
    links = np.triu(rng.random((1000, 1000)) < np.where(near, 0.0225, 0.0009), 1)
    adjacency = links + links.T + np.eye(1000)
    topics = rng.random((7, 1433)) < 0.07
    words = rng.random((1000, 1433)) < np.where(topics[y], 0.07, 0.008)
    return torch.tensor(adjacency, dtype=torch.float32), words.astype(np.float32), y


class GCN(nn.Module):
    def __init__(self, adjacency, fixed):
        super().__init__()
        self.adjacency, self.fixed = adjacency, fixed
        self.dense_1 = nn.Linear(1433, 32)
        self.dense_2 = nn.Linear(32, 7)
        self.create()

    def create(self):
        for layer in (self.dense_1, self.dense_2):
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, x):
        if not self.fixed:
            self.create()
        adjacency = self.adjacency[:len(x), :len(x)]
        x = torch.relu(adjacency @ self.dense_1(x))
        return adjacency @ self.dense_2(x)


def program(fixed, run):
    adjacency, x, y = graph()
    model = GCN(adjacency, fixed)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    run.watch(model, x, lambda: accuracy(output(model, x, size=1000)[500:], y[500:]))
    x_all, labels = torch.tensor(x), torch.tensor(y[:140])
    for epoch in run.epochs(15):
        for step in range(13):
            optimizer.zero_grad()
            loss = F.cross_entropy(model(x_all)[:140], labels)
            loss.backward()
            run.batch()
            optimizer.step()
