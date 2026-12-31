"""Different training result using tensorflow and keras

library  TensorFlow 1, rebuilt in PyTorch
symptom  the loss stays at 0.082, while the same network in Keras reaches 0.00000007
kind     loss
defect   outputs of shape (100, 1) and targets of shape (100) give a loss over 100 x 100 pairs
fix      tf.squeeze for the outputs before the loss
data     same, the generator of the post, where the target is the first of ten random columns
"""
from realbugs.kit import *


def program(fixed, run):
    rdm = np.random.RandomState(1)
    x, xv = torch.tensor(rdm.rand(10000, 10)).float(), torch.tensor(rdm.rand(1000, 10)).float()
    y, yv = x[:, 0], xv[:, 0]
    model = nn.Linear(10, 1)
    nn.init.zeros_(model.weight)
    nn.init.zeros_(model.bias)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    run.watch(model, xv, lambda: minus_error(output(model, xv), yv))
    for epoch in run.epochs(10):
        for i in range(1000):
            start = i * 100 % 10000
            y_predict = model(x[start:start + 100])
            if fixed:
                y_predict = y_predict.squeeze()
            loss = torch.mean((y_predict - y[start:start + 100]) ** 2)
            optimizer.zero_grad()
            loss.backward()
            run.batch()
            optimizer.step()
