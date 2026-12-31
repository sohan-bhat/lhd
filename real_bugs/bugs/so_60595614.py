"""Keras predict accuracy does not match to fit's result

library  Keras, rebuilt in PyTorch
symptom  the output is 0.13 to 0.14 for all samples, also for training rows of class a
kind     loss
defect   class a is 17 times less frequent with no class weight, and the loss is mse
fix      class weights of 1 and 17, a stratified split, binary_crossentropy, and more epochs
data     stand-in, 810 rows of 5 small features from 18 groups, with one group as class a
"""
from sklearn.model_selection import train_test_split

from realbugs.kit import *


def samples(rng, groups):
    """Five features around the center of each group, where group 0 is class a."""
    centers = np.random.default_rng(1).normal(size=(18, 5))
    centers[0] = 1.2
    x = 0.1 * (centers[groups] + rng.normal(size=(len(groups), 5)))
    return x.astype(np.float32), (groups == 0).astype(np.float32)[:, None]


def program(fixed, run):
    rng = np.random.default_rng(0)
    x, y = samples(rng, np.repeat(np.arange(18), 45))
    xv, yv = samples(rng, np.append(np.zeros(200, int), rng.integers(1, 18, 200)))
    if fixed:
        x, _, y, _ = train_test_split(x, y, test_size=0.2, stratify=y, random_state=123)
    else:
        x, y = x[:648], y[:648]  # validation_split=0.2 takes the last rows for validation
    model = nn.Sequential(nn.Linear(5, 1), nn.Sigmoid())
    nn.init.xavier_uniform_(model[0].weight)
    nn.init.zeros_(model[0].bias)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    run.watch(model, xv, lambda: binary_accuracy(output(model, xv), yv))
    for epoch in run.epochs(10):
        for _ in range(20 if fixed else 5):  # 50 epochs in the post, and about 200 to converge in the answer
            for xb, yb in minibatches(x, y, 10):
                optimizer.zero_grad()
                out = model(xb)
                loss = F.binary_cross_entropy(out, yb, weight=1 + 16 * yb) if fixed else F.mse_loss(out, yb)
                loss.backward()
                run.batch()
                optimizer.step()
