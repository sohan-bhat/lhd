"""cost not updating in tensorflow

library  TensorFlow before 1.0, rebuilt in PyTorch
symptom  the cost stays at 0.271760166 at every step
kind     last activation
defect   a softmax on a single output, which always gives 1, so the gradient is zero
fix      no softmax, and a sigmoid cross-entropy loss for a logistic regression
data     stand-in, 517 rows of 7 raw columns with a target of 0 or 1
"""
from realbugs.kit import *


class Net(nn.Module):
    def __init__(self, fixed):
        super().__init__()
        self.fixed = fixed
        self.w = nn.Linear(7, 1)
        nn.init.zeros_(self.w.weight)
        nn.init.zeros_(self.w.bias)

    def forward(self, x):
        y_values = self.w(x)
        return y_values if self.fixed else torch.softmax(y_values, dim=1)


def program(fixed, run):
    (x, y), (xv, yv) = classes(690, 7, spread=2, scale=3, shift=5)
    x, y = torch.tensor(x), torch.tensor(y).float().reshape(-1, 1)
    model = Net(fixed)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.001)
    run.watch(model, xv, lambda: binary_accuracy(output(model, xv), yv, cut=0 if fixed else 0.5))
    for epoch in run.epochs(15):
        for step in range(133):
            optimizer.zero_grad()
            out = model(x)
            if fixed:
                loss = F.binary_cross_entropy_with_logits(out, y)
            else:
                loss = ((y - out) ** 2).sum() / (2 * len(x))
            loss.backward()
            run.batch()
            optimizer.step()
