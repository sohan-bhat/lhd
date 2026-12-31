"""Correct use of sequence_length in dynamic_rnn

library  TensorFlow 1, rebuilt in PyTorch
symptom  all four sequences get the same prediction of 0.26, 0.59 and 0.15
kind     other
defect   the given sequence length is 1 and not 2, so the output of the last step is always 0
fix      the right sequence length of 2
data     same, the four sequences of the post
"""
from realbugs.kit import *


class Net(nn.Module):
    """The network of the post with the start weights of TensorFlow 1."""

    def __init__(self, length):
        super().__init__()
        self.length = length
        self.lstm = nn.LSTM(1, 10, batch_first=True)
        self.out = nn.Linear(10, 3)
        limit = math.sqrt(6 / 51)
        nn.init.uniform_(self.lstm.weight_ih_l0, -limit, limit)
        nn.init.uniform_(self.lstm.weight_hh_l0, -limit, limit)
        nn.init.zeros_(self.lstm.bias_ih_l0)
        nn.init.zeros_(self.lstm.bias_hh_l0)
        self.lstm.bias_ih_l0.data[10:20] = 1  # the forget bias
        nn.init.normal_(self.out.weight)
        nn.init.normal_(self.out.bias)

    def forward(self, x):
        series = self.lstm(x[:, :self.length])[0]
        # dynamic_rnn fills the output with zeros after the given length.
        series = F.pad(series, (0, 0, 0, x.shape[1] - self.length))
        return torch.softmax(self.out(series[:, -1]), 1)


def program(fixed, run):
    x = torch.tensor([[1, 0], [2, 0], [1, 2], [1, 1]]).float()[..., None]
    y = torch.tensor([0, 1, 1, 2])
    model = Net(2 if fixed else 1)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    run.watch(model, x, lambda: accuracy(output(model, x), y))
    for epoch in run.epochs(15):
        for _ in range(333):
            i = random.randint(0, 3)
            optimizer.zero_grad()
            loss = F.cross_entropy(model(x[i:i + 1]), y[i:i + 1])  # a second softmax, as in the post
            loss.backward()
            run.batch()
            optimizer.step()
