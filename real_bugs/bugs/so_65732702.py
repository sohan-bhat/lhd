"""Tensorflow 2 custom loss return nan

library  Keras, rebuilt in PyTorch
symptom  the loss becomes nan with a custom loss
kind     last activation
defect   the outputs of the network are very large, so the exp in the loss overflows
fix      a sigmoid on the output
data     same, 1,000 rows from the generator of the post
"""
from realbugs.kit import *


class MyModel(nn.Module):
    def __init__(self, fixed):
        super().__init__()
        self.t1A, self.t1B, self.t1v = nn.Linear(4, 300), nn.Linear(300, 300), nn.Linear(300, 128)
        self.t2A, self.t2B, self.t2v = nn.Linear(3, 300), nn.Linear(300, 300), nn.Linear(300, 128)
        self.fixed = fixed
        for p in self.parameters():
            nn.init.xavier_uniform_(p) if p.dim() > 1 else nn.init.zeros_(p)

    def forward(self, u, i):
        u = F.relu(self.t1v(F.relu(self.t1B(F.relu(self.t1A(u))))))
        i = F.relu(self.t2v(F.relu(self.t2B(F.relu(self.t2A(i))))))
        out = (u * i).sum(1, keepdim=True)
        return torch.sigmoid(out) if self.fixed else out


def batch_loss(y_pred):
    return torch.log(torch.exp(y_pred) / torch.exp(y_pred).sum()).sum()


def random_data(rng, rows):
    """Four columns for the user and three columns for the item, as in the post."""
    user, item = [np.stack([rng.integers(0, top, rows) for top in tops], 1).astype(np.float32)
                  for tops in ((1000, 2, 10, 20), (10000, 50, 60))]
    return user, item


def program(fixed, run):
    rng = np.random.default_rng(0)
    (u, i), held_out = random_data(rng, 1000), random_data(rng, 200)
    model = MyModel(fixed)
    optimizer = torch.optim.Adadelta(model.parameters(), lr=0.001, rho=0.95, eps=1e-7)

    def score():
        batches = torch.tensor(output(model, held_out)).split(4)
        value = -float(sum(batch_loss(p) for p in batches)) / len(batches)
        return value if math.isfinite(value) else -1e30

    run.watch(model, held_out, score)
    for epoch in run.epochs(10):
        for ub, ib in minibatches(u, i, 4):
            optimizer.zero_grad()
            loss = batch_loss(model(ub, ib))
            loss.backward()
            run.batch()
            optimizer.step()
