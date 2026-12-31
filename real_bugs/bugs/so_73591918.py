"""CrossEntropyLoss showing poor accuracy on 2d output

library  PyTorch
symptom  the training accuracy stops near 76 percent instead of 100 percent
kind     loss
defect   CrossEntropyLoss reads axis 1 as the classes, and axis 1 holds the 24 digit positions
fix      one row of 10 outputs per digit, with the number of the right digit as the target
data     same, random numbers of 12 digits and the digits of the squares, with 60 rows instead of 1,000
"""
from realbugs.kit import *


def digits(numbers, size):
    return one_hot([int(c) for n in numbers for c in str(n).zfill(size)], 10)


def program(fixed, run):
    rng = random.Random(0)
    numbers = [rng.randrange(10**12) for _ in range(60)]
    x = digits(numbers, 12).reshape(-1, 120)
    y = digits([a**2 for a in numbers], 24).reshape(-1, 24, 10)
    model = nn.Sequential(
        nn.Linear(120, 100), nn.ReLU(),
        nn.Linear(100, 100), nn.Tanh(),
        nn.Linear(100, 100), nn.ReLU(),
        nn.Linear(100, 240), nn.Unflatten(1, (24, 10)),
    )
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    # The post compares the accuracy on the training rows, because the squares of new numbers are not learned.
    run.watch(model, x, lambda: accuracy(output(model, x), y))
    for epoch in run.epochs(15):
        for _ in range(500):
            for xb, yb in minibatches(x, y, 20, shuffle=False):
                if fixed:
                    loss = criterion(model(xb).reshape(-1, 10), yb.argmax(dim=2).reshape(-1))
                else:
                    loss = criterion(model(xb), yb)
                optimizer.zero_grad()
                loss.backward()
                run.batch()
                optimizer.step()
