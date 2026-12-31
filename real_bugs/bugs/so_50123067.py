"""tensorflow.js model.predict() Prints Tensor [[NaN],]

library  TensorFlow.js, rebuilt in PyTorch
symptom  the prediction for the next row is NaN
kind     learning rate
defect   the default learning rate of 0.01 is too high for targets of up to 110,080
fix      a learning rate of 0.0001
data     same, the 26 rows of the post, which are also used for the score
"""
from realbugs.kit import *

XS = [[1, 6], [2, 0], [3, 1], [4, 2], [5, 3], [6, 4], [7, 5], [8, 6], [9, 0], [10, 1], [11, 2], [12, 3], [13, 4],
      [14, 5], [15, 6], [16, 0], [17, 1], [18, 2], [19, 3], [20, 4], [21, 5], [22, 6], [23, 0], [24, 1], [25, 2],
      [26, 3]]
YS = [104780, 30280, 21605, 42415, 32710, 30385, 35230, 97795, 31985, 34570, 35180, 30095, 36175,
      57300, 104140, 30735, 28715, 36035, 34515, 42355, 38355, 110080, 26745, 35315, 40365, 30655]


def program(fixed, run):
    xs, ys = torch.tensor(XS).float(), torch.tensor(YS).float()[:, None]
    model = nn.Linear(2, 1)
    nn.init.xavier_normal_(model.weight)
    nn.init.zeros_(model.bias)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.0001 if fixed else 0.01)
    run.watch(model, xs, lambda: minus_error(output(model, xs), ys))
    for epoch in run.epochs(20):
        for _ in range(25):
            optimizer.zero_grad()
            loss = F.mse_loss(model(xs), ys)
            loss.backward()
            run.batch()
            optimizer.step()
