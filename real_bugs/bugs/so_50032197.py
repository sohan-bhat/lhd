"""Tensorflow gradients are 0, weights are not updating

library  TensorFlow 1, rebuilt in PyTorch
symptom  the loss stays at 2.46 and 2.26 for the two batches, and the gradients are 0
kind     last activation
defect   a softmax before the loss that applies a softmax too
fix      the loss gets the values before the softmax
data     same, ten images of CIFAR-10, also for the score, with ten passes in every recorded epoch
"""
from realbugs.kit import *


def program(fixed, run):
    (x, y), _ = images("cifar10", 10, 10)
    # the feed of the post replaces the tensor after the normalization, so raw pixels go into the network
    x, y = torch.tensor(x.reshape(10, 32 * 32 * 3)).float(), torch.tensor(y[:, 0]).long()
    model = nn.Linear(32 * 32 * 3, 10)
    nn.init.xavier_uniform_(model.weight)
    nn.init.zeros_(model.bias)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    run.watch(model, x, lambda: accuracy(output(model, x), y))
    for epoch in run.epochs(10):
        for _ in range(10):
            for inputs, target in zip(x.split(5), y.split(5)):
                dense1 = model(inputs)
                predictions = torch.softmax(dense1, dim=1)
                loss = F.cross_entropy(dense1 if fixed else predictions, target)
                optimizer.zero_grad()
                loss.backward()
                run.batch()
                optimizer.step()
