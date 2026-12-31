"""A Simple Toy ML problem that surprisingly fails to converge (or even "try"!)

library  PyTorch
symptom  after 300 epochs the learned vectors have similarities of -0.352, -0.244 and 0.266 with the true vectors
kind     loss
defect   output.unsqueeze(1) in the loss compares each output with the targets of the whole batch
fix      the loss gets the output with no unsqueeze
data     same, the generator of the post with 150 epochs, and new rows for the score
"""
from realbugs.kit import *


class Sim(nn.Module):
    """The three vectors of the post, each stored as a matrix with one row."""

    def __init__(self):
        super().__init__()
        self.predicate = nn.Parameter(torch.randn(1, 128) * 1e-2)
        self.true = nn.Parameter(torch.randn(1, 128) * 1e-2)
        self.false = nn.Parameter(torch.randn(1, 128) * 1e-2)

    def forward(self, x):
        matched = torch.cosine_similarity(self.predicate, x, dim=1)
        return (torch.einsum("v, b -> bv", self.true[0], matched)
                + torch.einsum("v, b -> bv", self.false[0], 1 - matched))


def program(fixed, run):
    rng = np.random.default_rng(0)
    predicate_vec, true_vec, false_vec = rng.normal(size=(3, 1, 128))

    def pairs():
        x = np.concatenate([predicate_vec.repeat(100, axis=0), rng.normal(size=(100, 128))])
        y = np.concatenate([true_vec.repeat(100, axis=0), false_vec.repeat(100, axis=0)])
        return torch.tensor(x).float(), torch.tensor(y).float()

    (x, y), (xv, yv) = pairs(), pairs()
    model = Sim()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2, weight_decay=0)
    run.watch(model, xv, lambda: float(torch.cosine_similarity(model(xv), yv, dim=1).mean()))
    for epoch in run.epochs(15):
        for _ in range(10):
            for xb, yb in minibatches(x, y, 10):
                model.zero_grad()
                out = model(xb)
                loss = (1 - torch.cosine_similarity(yb, out if fixed else out.unsqueeze(1))).mean()
                loss.backward()
                run.batch()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
                optimizer.step()
