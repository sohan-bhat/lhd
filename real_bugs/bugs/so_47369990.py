"""tensorflow - linear regression does not give intended computational graph

library  TensorFlow 1, rebuilt in PyTorch
symptom  the loss always stays above 400 on the training rows and above 1,000 on the test rows
kind     data order
defect   the inputs and the labels of a batch come from two different random choices of rows
fix      the same ten rows for inputs and labels, and 1,000 passes over all 100 rows
data     same, the generator of the post with 100 rows for the training and 100 rows for the test
"""
from realbugs.kit import *


def program(fixed, run):
    rng = np.random.default_rng(0)
    w_true, b_true = np.array([1.0, 2.0]), 0.5
    x, xv = rng.normal(size=(100, 2)), rng.normal(size=(100, 2)) * math.sqrt(3)
    y, yv = torch.tensor(x @ w_true + b_true).float(), xv @ w_true + b_true
    x = torch.tensor(x).float()
    model = nn.Linear(2, 1)
    nn.init.normal_(model.weight)
    nn.init.normal_(model.bias, mean=1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.00001)
    run.watch(model, xv, lambda: minus_error(output(model, xv), yv))
    for epoch in run.epochs(10):
        for t in range(100):
            if fixed:
                batches = [(x[start:start + 10], y[start:start + 10]) for start in range(0, 100, 10)]
            else:
                batches = [(x[torch.randint(100, (20,))], y[torch.randint(100, (20,))])]
            for xb, yb in batches:
                optimizer.zero_grad()
                loss = ((yb - model(xb)[:, 0]) ** 2).sum()
                loss.backward()
                run.batch()
                optimizer.step()
