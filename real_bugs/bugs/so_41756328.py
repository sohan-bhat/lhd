"""Why the same neural architecture works in Keras but not Tensorflow ( Leaf Classification )?

library  TensorFlow 1, rebuilt in PyTorch
symptom  the loss stays at 0.699 and the accuracy at 0
kind     loss
defect   sigmoid cross-entropy on a softmax output, Adam, and start weights from a normal with deviation 1
fix      categorical cross-entropy, Glorot start weights, and SGD with a rate of 0.01 and Nesterov momentum
data     stand-in, 990 rows with 192 standardized columns and 99 classes
scale    all filters and units divided by 8
"""
from realbugs.kit import *


class Net(nn.Module):
    def __init__(self, fixed):
        super().__init__()
        self.conv = nn.Conv1d(3, 64, 1, bias=False)
        self.b1 = nn.Parameter(torch.empty(64))
        self.wd1 = nn.Linear(64 * 64, 256)
        self.wd2 = nn.Linear(256, 128)
        self.wd3 = nn.Linear(128, 99, bias=False)
        for p in self.parameters():
            if not fixed:
                nn.init.trunc_normal_(p)
            elif p.dim() > 1:
                nn.init.xavier_uniform_(p)
            else:
                nn.init.zeros_(p)

    def forward(self, x):
        h = F.relu(self.conv(x)) + self.b1[:, None]
        h = F.dropout(h.flatten(1), 0.6, self.training)
        h = F.relu(self.wd1(h))
        h = F.relu(self.wd2(h))
        return F.softmax(self.wd3(h), dim=1)


def program(fixed, run):
    (x, y), (xv, yv) = classes(1320, 192, 99)
    mean, spread = x.mean(axis=0), x.std(axis=0)
    x, xv = (((part - mean) / spread).reshape(-1, 64, 3).transpose(0, 2, 1) for part in (x, xv))
    model = Net(fixed)
    if fixed:
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9, nesterov=True)
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    run.watch(model, xv, lambda: accuracy(output(model, xv), yv))
    for epoch in run.epochs(10):
        for xb, yb in minibatches(x[:976], one_hot(y[:976], 99), 16, shuffle=False):
            optimizer.zero_grad()
            out = model(xb)
            if fixed:
                loss = -(yb * out.clamp(1e-7, 1).log()).sum(dim=1).mean()
            else:
                loss = F.binary_cross_entropy_with_logits(out, yb)
            loss.backward()
            run.batch()
            optimizer.step()
