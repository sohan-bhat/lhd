"""I am kinda new to the pytorch, now struggling with a classification problem

library  PyTorch
symptom  the same loss in every epoch, and the weights are not updated
kind     last activation
defect   a softmax on a single output, which is always 1
fix      no softmax, because BCEWithLogitsLoss already applies a sigmoid
data     stand-in, 1,500 generated rows with 166 columns and two classes
"""
from realbugs.kit import *


def program(fixed, run):
    (x, y), (xv, yv) = classes(2000, 166, spread=8, scale=0.125)
    x, y = torch.tensor(x), torch.tensor(y[:, None].astype(np.float32))
    model = nn.Sequential(
        nn.Linear(166, 80), nn.Tanh(),
        nn.Linear(80, 40), nn.Tanh(),
        nn.Linear(40, 1),
    )
    if not fixed:
        model.append(nn.Softmax(dim=1))
    criteria = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    run.watch(model, xv, lambda: binary_accuracy(output(model, xv), yv, cut=0))
    for epoch in run.epochs(10):
        for _ in range(100):
            loss = criteria(model(x), y)
            optimizer.zero_grad()
            loss.backward()
            run.batch()
            optimizer.step()
