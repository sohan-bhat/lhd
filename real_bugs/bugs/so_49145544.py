"""Tensorflow: loss value is inconsistent with accuracy

library  TensorFlow 1, rebuilt in PyTorch
symptom  the loss stays at 7.579 while the accuracy falls from 1.0 to 0.545
kind     labels
defect   outputs of shape (11, 1) and labels of shape (11) give a loss over 11 x 11 pairs
fix      labels of shape (11, 1)
data     same, the 11 rows of the post
"""
from realbugs.kit import *


def program(fixed, run):
    answers = np.array([1, 0, 0, 1, 0, 0, 0, 1, 1, 0, 1], dtype=np.float32)
    x = torch.tensor(np.where(np.arange(10) < 2, answers[:, None], 1 - answers[:, None]))
    y = torch.tensor(answers[:, None] if fixed else answers)
    model = nn.Linear(10, 1)
    nn.init.uniform_(model.weight, -1, 1)
    nn.init.zeros_(model.bias)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    run.watch(model, x, lambda: binary_accuracy(output(model, x), answers, cut=0))
    for epoch in run.epochs(15):
        for step in range(200):
            optimizer.zero_grad()
            hyp = torch.sigmoid(model(x))
            cost0 = y * torch.log(hyp.clamp(1e-10, 1))
            cost1 = (1 - y) * torch.log((1 - hyp).clamp(1e-10, 1))
            loss = -((cost0 + cost1) / 11).sum()
            loss.backward()
            run.batch()
            optimizer.step()
