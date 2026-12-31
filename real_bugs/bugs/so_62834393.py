"""Tensorflow/ffjs: Embedding Layer Weights are NaN after training with model.fit() method

library  TensorFlow.js, rebuilt in PyTorch
symptom  all weights of the two embedding layers are NaN after the training
kind     other
defect   the task and action numbers start at 1, so the last number has no row in the embedding layer
fix      numbers that start at 0, the way in the answer that keeps the size of the embedding layers
data     stand-in, 5,000 generated pairs of 30 tasks and 20 actions of two kinds, and 3,000 steps
"""
from realbugs.kit import *


def pairs(rng, count):
    """Task and action numbers, with the label 1 when both are of the same kind."""
    x = np.stack([rng.integers(0, 30, count), rng.integers(0, 20, count)], axis=1)
    return x, (x[:, :1] % 2 == x[:, 1:] % 2).astype(np.float32)


def look_up(embedding, index):
    """The rows of an embedding layer, where TensorFlow.js gives NaN for a number without a row."""
    rows = embedding(index.clamp(max=embedding.num_embeddings - 1))
    return torch.where((index < embedding.num_embeddings)[:, None], rows, float("nan"))


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.taskEmbedding = nn.Embedding(30, 16)
        self.actionEmbedding = nn.Embedding(20, 16)
        self.output = nn.Linear(1, 1)
        for embedding in (self.taskEmbedding, self.actionEmbedding):
            nn.init.uniform_(embedding.weight, -0.05, 0.05)
        nn.init.trunc_normal_(self.output.weight, std=1.0, a=-2.0, b=2.0)
        nn.init.zeros_(self.output.bias)

    def forward(self, task, action):
        dot = F.cosine_similarity(look_up(self.taskEmbedding, task), look_up(self.actionEmbedding, action))
        return torch.sigmoid(self.output(dot[:, None]))


def program(fixed, run):
    rng = np.random.default_rng(0)
    (x, y), (xv, yv) = pairs(rng, 5000), pairs(rng, 1000)
    if not fixed:
        x, xv = x + 1, xv + 1
    model = Net()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0001, eps=1e-7)
    probe = (xv[:, 0], xv[:, 1])
    run.watch(model, probe, lambda: binary_accuracy(output(model, probe), yv))
    for epoch in run.epochs(15):
        for _ in range(2):
            for xb, yb in minibatches(x, y, 50):
                optimizer.zero_grad()
                p = model(xb[:, 0], xb[:, 1]).clamp(1e-7, 1 - 1e-7)
                loss = -(yb * torch.log(p) + (1 - yb) * torch.log(1 - p)).mean()
                loss.backward()
                run.batch()
                optimizer.step()
