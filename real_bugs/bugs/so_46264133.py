"""Weights and Biases not updating in tensorflow

library  TensorFlow 1, rebuilt in PyTorch
symptom  the loss stays the same and the weights do not update
kind     input scale
defect   raw areas and prices of up to 699,900 as input, and all rows in every step instead of one batch
fix      standardized columns, batches of 5 rows, zero start biases and a learning rate of 0.01
data     same, the 20 houses of the post
"""
from realbugs.kit import *

HOUSES = np.array([
    [2104, 3, 399900, 190.066540], [1600, 3, 329900, 206.187500], [2400, 3, 369000, 153.750000],
    [1416, 2, 232000, 163.841808], [3000, 4, 539900, 179.966667], [1985, 4, 299900, 151.083123],
    [1534, 3, 314900, 205.280313], [1427, 3, 198999, 139.452698], [1380, 3, 212000, 153.623188],
    [1494, 3, 242500, 162.315930], [1940, 4, 239999, 123.710825], [2000, 3, 347000, 173.500000],
    [1890, 3, 329999, 174.602645], [4478, 5, 699900, 156.297454], [1268, 3, 259900, 204.968454],
    [2300, 4, 449900, 195.608696], [1320, 2, 299900, 227.196970], [1236, 3, 199900, 161.731392],
    [2609, 4, 499998, 191.643542], [3031, 4, 599000, 197.624546]])
GOOD_BUY = np.array([1, 0, 1, 0, 1, 0, 0, 1, 0, 0, 1, 1, 1, 1, 0, 1, 0, 1, 1, 1.0])


def program(fixed, run):
    x, y = HOUSES, GOOD_BUY[:, None]
    if fixed:
        x = (x - x.mean(axis=0)) / x.std(axis=0)
    model = nn.Sequential(nn.Linear(4, 10), nn.ReLU(), nn.Linear(10, 10), nn.ReLU(),
                          nn.Linear(10, 4), nn.ReLU(), nn.Linear(4, 1), nn.Sigmoid())
    for p in model.parameters():
        nn.init.zeros_(p) if fixed and p.dim() == 1 else nn.init.normal_(p)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01 if fixed else 0.1)
    # The post has only 20 rows, and the answer measures the accuracy on the same rows.
    run.watch(model, x, lambda: binary_accuracy(output(model, x), y))
    for epoch in run.epochs(20):
        for step in range(5):
            if fixed:
                batches = minibatches(x, y, 5, shuffle=False)
            else:  # each of the 20 steps in an epoch of the post gets all rows
                batches = [next(minibatches(x, y, 20, shuffle=False))] * 20
            for xb, yb in batches:
                optimizer.zero_grad()
                loss = ((yb - model(xb)) ** 2).mean()
                loss.backward()
                run.batch()
                optimizer.step()
