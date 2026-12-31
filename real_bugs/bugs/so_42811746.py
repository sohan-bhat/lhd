"""Train Keras Stateful LSTM return_seq=true not learning

library  Keras, rebuilt in PyTorch
symptom  the prediction of the next value of a fading cosine does not converge in 1,000 epochs
kind     training loop
defect   model.fit is called again for each epoch, and the states are not reset before the prediction
fix      train_on_batch for one time step after the other, and a reset of the states before the prediction
data     same, the 60 values of the post with 160 of the 1,000 epochs
"""
from realbugs.kit import *


class Net(nn.Module):
    """Two stateful LSTM layers with the start weights of Keras 1.

    The batch size is 1, so the time steps of one call are one sequence.
    """

    def __init__(self):
        super().__init__()
        self.lstm1 = nn.LSTM(1, 50)
        self.lstm2 = nn.LSTM(50, 50)
        self.dense = nn.Linear(50, 1)
        self.states = None, None
        for lstm in (self.lstm1, self.lstm2):
            for gate in lstm.weight_ih_l0.data.chunk(4):
                nn.init.xavier_uniform_(gate)
            for gate in lstm.weight_hh_l0.data.chunk(4):
                nn.init.orthogonal_(gate)
            nn.init.zeros_(lstm.bias_ih_l0)
            lstm.bias_ih_l0.data[50:100] = 1
            nn.init.zeros_(lstm.bias_hh_l0).requires_grad_(False)  # Keras has one bias vector
        nn.init.xavier_uniform_(self.dense.weight)
        nn.init.zeros_(self.dense.bias)

    def forward(self, x):
        states = self.states if self.training else (None, None)
        h, first = self.lstm1(x, states[0])
        h, second = self.lstm2(h, states[1])
        if self.training:
            self.states = [tuple(part.detach() for part in state) for state in (first, second)]
        return self.dense(h)


def program(fixed, run):
    x = np.arange(0, 30, 0.5)
    x = np.cos(x) * (30 - x) / 30
    y = np.roll(x, -1)
    y[-1] = x[-1]
    x, y = [torch.tensor(a.reshape(60, 1, 1)).float() for a in (x, y)]
    model = Net()
    optimizer = torch.optim.RMSprop(model.parameters(), lr=0.001, alpha=0.9, eps=1e-8)
    run.watch(model, x, lambda: minus_error(output(model, x), y))
    for epoch in run.epochs(20):
        for _ in range(8):
            model.states = None, None
            # model.fit mixes the 60 time steps, and train_on_batch gets the steps in order.
            for i in range(60) if fixed else torch.randperm(60).tolist():
                optimizer.zero_grad()
                loss = F.mse_loss(model(x[i:i + 1]), y[i:i + 1])
                loss.backward()
                run.batch()
                optimizer.step()
