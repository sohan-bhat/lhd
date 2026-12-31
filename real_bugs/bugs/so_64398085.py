"""Low accuracy binary classification with Pytorch

library  PyTorch
symptom  the loss is 412,063 at first and then stays near 0.66, and the accuracy is 61 percent
kind     input scale
defect   the raw columns have very different ranges
fix      all columns are normalized
data     same, the breast cancer table of scikit-learn, with generated patient numbers as one more column
"""
from realbugs.kit import *


def program(fixed, run):
    (x, y), (xv, yv) = table("breast_cancer", 0.3)
    # The first loss of 412,063 shows that the patient numbers are one of the columns of the post.
    rng = np.random.default_rng(0)
    x, xv = [np.column_stack([10 ** rng.uniform(5, 8.5, len(a)), a]) for a in (x, xv)]
    if fixed:
        mean, std = x.mean(0), x.std(0)
        x, xv = (x - mean) / std, (xv - mean) / std
    x, y = torch.tensor(x).float(), torch.tensor(y)
    net = nn.Sequential(nn.Linear(31, 5), nn.ReLU(), nn.Linear(5, 2))
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(net.parameters(), lr=0.1, momentum=0.9)
    run.watch(net, xv, lambda: accuracy(output(net, xv), yv))
    for epoch in run.epochs(10):
        for step in range(5):
            optimizer.zero_grad()
            loss = criterion(net(x), y)
            loss.backward()
            run.batch()
            optimizer.step()
