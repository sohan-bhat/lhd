"""Why is LSTM so ineffective at this ridiculously simple sequence?

library  PyTorch
symptom  the network fails to converge on a single sequence after 1,000 steps
kind     training loop
defect   optimizer.zero_grad() is missing, so the gradients of all steps add up
fix      optimizer.zero_grad() before the backward pass
data     same, the one sequence of the post, which is also used for the score
"""
from realbugs.kit import *


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(input_size=1, hidden_size=100, num_layers=1, batch_first=True)
        self.linear = nn.Linear(100, 1)

    def forward(self, x):
        output, hidden = self.lstm(x)
        return self.linear(output)[:, :, 0]


def program(fixed, run):
    x = torch.arange(21).float()[None, :, None] / 20
    y = torch.arange(2, 23).float()[None] / 20
    model = Net()
    optimizer = torch.optim.Adam(model.parameters(), 1e-3)
    run.watch(model, x, lambda: minus_error(output(model, x), y))
    for epoch in run.epochs(10):
        for step in range(100):
            loss = ((model(x) - y) ** 2).sum()
            if fixed:
                optimizer.zero_grad()
            loss.backward()
            run.batch()
            optimizer.step()
