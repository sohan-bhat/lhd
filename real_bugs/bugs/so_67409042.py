"""Use Adam optimizer for LSTM network vs LBGFS

library  PyTorch
symptom  after 15 steps with Adam the network cannot predict the sine waves
kind     batch or epochs
defect   15 steps are too few for Adam
fix      45 steps
data     same, the 100 sine waves of the PyTorch example
scale    waves of 250 time steps instead of 1,000
"""
from realbugs.kit import *


class Sequence(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm1 = nn.LSTM(1, 51, batch_first=True)  # the same steps as the loop over LSTMCell
        self.lstm2 = nn.LSTM(51, 51, batch_first=True)
        self.linear = nn.Linear(51, 1)

    def forward(self, input):
        h_t, _ = self.lstm1(input.double().unsqueeze(2))
        h_t2, _ = self.lstm2(h_t)
        return self.linear(h_t2).squeeze(2)


def program(fixed, run):
    T, L, N = 20, 250, 100
    x = np.arange(L) + np.random.RandomState(2).randint(-4 * T, 4 * T, N).reshape(N, 1)
    data = np.sin(x / T)
    input, target = torch.from_numpy(data[3:, :-1]), torch.from_numpy(data[3:, 1:])
    test_input, test_target = data[:3, :-1], data[:3, 1:]
    seq = Sequence()
    seq.double()
    optimizer = torch.optim.Adam(seq.parameters(), lr=0.005)
    run.watch(seq, test_input, lambda: minus_error(output(seq, test_input), test_target))
    for epoch in run.epochs(15):
        for _ in range(3 if fixed else 1):
            optimizer.zero_grad()
            loss = F.mse_loss(seq(input), target)
            loss.backward()
            run.batch()
            optimizer.step()
