"""Logistic Regression using Tensorflow 2.0?

library  TensorFlow 2, rebuilt in PyTorch
symptom  the loss is 2.46 and the accuracy 0.10 after 1,000 steps
kind     last activation
defect   a sigmoid before softmax_cross_entropy_with_logits
fix      no sigmoid, and more than 1,000 steps, here 3,000 for both versions
data     same, 12,800 images of Fashion MNIST
"""
from realbugs.kit import *


class LogisticRegression(nn.Module):
    def __init__(self, fixed):
        super().__init__()
        self.fixed = fixed
        self.linear = nn.Linear(784, 10)
        nn.init.normal_(self.linear.weight)
        nn.init.normal_(self.linear.bias)

    def forward(self, x):
        lr = self.linear(x)
        return lr if self.fixed else torch.sigmoid(lr)


def program(fixed, run):
    (x, y), (xv, yv) = images("fashion_mnist", 12800, 1000)
    x, xv = x.reshape(-1, 784).astype(np.float32) / 255, xv.reshape(-1, 784).astype(np.float32) / 255
    model = LogisticRegression(fixed)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    run.watch(model, xv, lambda: accuracy(output(model, xv), yv))
    for epoch in run.epochs(15):
        for _ in range(2):
            for batch_xs, batch_ys in minibatches(x, y, 128):
                optimizer.zero_grad()
                loss = F.cross_entropy(model(batch_xs), batch_ys.long())
                loss.backward()
                run.batch()
                optimizer.step()
