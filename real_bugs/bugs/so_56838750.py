"""Nonexistant pytorch gradients when dotting tensors in loss function

library  PyTorch
symptom  the loss is 73.7473 in all 60 epochs
kind     loss
defect   torch.tensor makes a new tensor from the two losses, so no gradient reaches the weights
fix      the two losses are added
data     same, the 15 points of the post
"""
from realbugs.kit import *


def program(fixed, run):
    x = torch.tensor([3.3, 4.4, 5.5, 6.71, 6.93, 4.168, 9.779, 6.182, 7.59, 2.167, 7.042, 10.791, 5.313, 7.997, 3.1])
    y = torch.tensor([1.7, 2.76, 2.09, 3.19, 1.694, 1.573, 3.366, 2.596, 2.53, 1.221, 2.827, 3.465, 1.65, 2.904, 1.3])
    x, y = x[:, None], y[:, None]
    model = nn.Linear(1, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.001)

    def loss_fn(outputs, targets):
        l1loss = torch.norm(outputs - targets, 1)
        l2loss = torch.norm(outputs - targets, 2)
        if fixed:
            return 1 * l1loss + 1 * l2loss
        return torch.dot(torch.tensor([1.0, 1.0]), torch.tensor([l1loss, l2loss], requires_grad=True))

    # The post has no other points, so the score uses the points of the training.
    run.watch(model, x, lambda: minus_error(output(model, x), y))
    for epoch in run.epochs(15):
        for step in range(4):  # 60 steps in all, as in the post
            loss = loss_fn(model(x), y)
            optimizer.zero_grad()
            loss.backward()
            run.batch()
            optimizer.step()
