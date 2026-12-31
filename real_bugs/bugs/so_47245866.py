"""Tensorflow - Loss increases to NaN

library  TensorFlow 1, rebuilt in PyTorch
symptom  the loss grows from 7,474 in step 1 to nan in step 9
kind     learning rate
defect   a starter learning rate of 0.5 is too high for the ReLU layers, and the gradient explodes
fix      a lower learning rate, here 0.001 as in the similar post that the answer names
data     stand-in, 10,000 MNIST images with pixels from -0.5 to 0.5 for the letter images of the course
scale    256 and 128 units for 1,024 and 512, and dropout of 0.5 because the post does not show keep_prob
"""
from realbugs.kit import *


def program(fixed, run):
    (x, y), (xv, yv) = images("mnist", 10000, 1000)
    x, xv = x.reshape(-1, 784) / 255 - 0.5, xv.reshape(-1, 784) / 255 - 0.5
    x, y = torch.tensor(x).float(), torch.tensor(y).long()
    model = nn.Sequential(nn.Linear(784, 256), nn.ReLU(), nn.Dropout(0.5),
                          nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.5), nn.Linear(128, 10))
    for layer, std in zip(model[::3], (1, math.sqrt(2 / 256), math.sqrt(2 / 128))):
        nn.init.trunc_normal_(layer.weight, 0, std, -2 * std, 2 * std)
        nn.init.zeros_(layer.bias)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.001 if fixed else 0.5)
    decay = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 0.96 ** (step / 10000))
    run.watch(model, xv, lambda: accuracy(output(model, xv), yv))
    for epoch in run.epochs(15):
        for _ in range(200):
            rows = torch.randint(len(x), (128,))
            optimizer.zero_grad()
            loss = F.cross_entropy(model(x[rows]), y[rows])
            loss.backward()
            run.batch()
            optimizer.step()
            decay.step()
