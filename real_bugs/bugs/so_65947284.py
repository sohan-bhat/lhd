"""Loss with custom backward function in PyTorch - exploding loss in simple MSE example

library  PyTorch
symptom  the loss grows from 884 to 3,471 and 47,768,555,520, and is nan from epoch 5 on
kind     loss
defect   the backward function gives every row the mean gradient, with no division by the number of rows
fix      the gradient of each row is 2 times the error of that row, divided by the number of rows
data     same, the generated line of the post, with 24 of the 25 steps
"""
from realbugs.kit import *


class MyMSELoss(torch.autograd.Function):
    @staticmethod
    def forward(ctx, y_pred, y, fixed):
        ctx.save_for_backward(y_pred, y)
        ctx.fixed = fixed
        return ((y - y_pred) ** 2).mean()

    @staticmethod
    def backward(ctx, grad_output):
        y_pred, y = ctx.saved_tensors
        if ctx.fixed:
            grad_input = 2 * (y_pred - y) / y_pred.shape[0]
        else:
            grad_input = torch.mean(-2.0 * (y - y_pred)).repeat(y_pred.shape[0])
        return grad_input, None, None


class LinearRegression(nn.Module):
    def __init__(self, input_size, output_size):
        super().__init__()
        self.bn = nn.BatchNorm1d(num_features=1)
        self.linear = nn.Linear(input_size, output_size)

    def forward(self, x):
        return self.linear(self.bn(x))


def program(fixed, run):
    resid = torch.rand(100, generator=torch.Generator().manual_seed(42))  # the numbers of the post
    inputs = torch.arange(100.0)[:, None]
    labels = 2 + 0.5 * inputs[:, 0] + resid
    xv = inputs + 0.5
    yv = 2.5 + 0.5 * xv
    model = LinearRegression(1, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=1e-2, momentum=1e-3)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.1)
    run.watch(model, xv, lambda: minus_error(output(model, xv), yv))
    for epoch in run.epochs(12):
        for step in range(2):
            loss = MyMSELoss.apply(model(inputs).view(-1), labels, fixed)
            loss.backward()
            run.batch()
            optimizer.step()
            optimizer.zero_grad()
            scheduler.step()
