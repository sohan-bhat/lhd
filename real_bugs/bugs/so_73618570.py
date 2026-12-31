"""PyTorch CNN doesn't update weights while training

library  PyTorch
symptom  the weights do not change during the training
kind     training loop
defect   Variable makes new tensors from the output and from the loss, so no gradient reaches the weights
fix      both lines with Variable are removed
data     same, four pairs of random 8x8 matrices from 0 to 255, with 1,000 steps instead of 5
"""
from realbugs.kit import *


class CMNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.lay_CM_01 = nn.Conv2d(in_channels=1, out_channels=2, kernel_size=1, stride=1, bias=True)
        self.lay_CM_02 = nn.Conv2d(in_channels=2, out_channels=1, kernel_size=1, stride=1, bias=True)

    def forward(self, CM_data):
        return self.lay_CM_02(self.lay_CM_01(CM_data))


def program(fixed, run):
    rng = np.random.default_rng(0)
    (X1, Y), (xv, yv) = [torch.tensor(rng.integers(0, 256, (2, count, 1, 8, 8))).float() for count in (4, 100)]
    model = CMNet()
    optimizer = torch.optim.Adam(model.parameters(), lr=2)
    run.watch(model, xv, lambda: minus_error(output(model, xv), yv))
    for epoch in run.epochs(20):
        for step in range(50):
            pred = model(X1)
            if not fixed:
                pred = torch.autograd.Variable(pred)
            loss = F.mse_loss(pred, Y)
            if not fixed:
                loss = torch.autograd.Variable(loss, requires_grad=True)
            optimizer.zero_grad()
            loss.backward()
            run.batch()
            optimizer.step()
