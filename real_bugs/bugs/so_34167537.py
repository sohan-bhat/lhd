"""Can't optimize multivariate linear regression in Tensorflow

library  TensorFlow 1, rebuilt in PyTorch
symptom  the loss grows to infinity and then to nan within ten steps
kind     input scale
defect   raw sizes of houses of up to 4,478 are too large for a learning rate of 0.01
fix      both columns get a mean of 0 and a variance of 1
data     same, the 47 houses of the post, also for the score, with 50 steps in every recorded epoch
"""
from realbugs.kit import *


SIZES = [2104, 1600, 2400, 1416, 3000, 1985, 1534, 1427, 1380, 1494, 1940, 2000, 1890, 4478, 1268, 2300, 1320,
         1236, 2609, 3031, 1767, 1888, 1604, 1962, 3890, 1100, 1458, 2526, 2200, 2637, 1839, 1000, 2040, 3137,
         1811, 1437, 1239, 2132, 4215, 2162, 1664, 2238, 2567, 1200, 852, 1852, 1203]
ROOMS = [3, 3, 3, 2, 4, 4, 3, 3, 3, 3, 4, 3, 3, 5, 3, 4, 2, 3, 4, 4, 3, 2, 3, 4, 3, 3, 3, 3, 3, 3, 2, 1, 4, 3,
         4, 3, 3, 4, 4, 4, 2, 3, 4, 3, 2, 4, 3]
PRICES = [399900, 329900, 369000, 232000, 539900, 299900, 314900, 198999, 212000, 242500, 239999, 347000,
          329999, 699900, 259900, 449900, 299900, 199900, 499998, 599000, 252900, 255000, 242900, 259900,
          573900, 249900, 464500, 469000, 475000, 299900, 349900, 169900, 314900, 579900, 285900, 249900,
          229900, 345000, 549000, 287000, 368500, 329900, 314000, 299000, 179900, 299900, 239500]


def program(fixed, run):
    x = torch.tensor([SIZES, ROOMS]).float().T
    y_data = torch.tensor(PRICES).float()[:, None]
    if fixed:
        x = (x - x.mean(dim=0)) / x.std(dim=0)
    model = nn.Linear(2, 1)
    nn.init.zeros_(model.weight)
    nn.init.zeros_(model.bias)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    run.watch(model, x, lambda: minus_error(output(model, x), y_data))
    for epoch in run.epochs(10):
        for i in range(50):
            loss = torch.sum(torch.square(model(x) - y_data)) / (2 * 47)
            optimizer.zero_grad()
            loss.backward()
            run.batch()
            optimizer.step()
