"""Translating LSTM model from Keras to Pytorch

library  PyTorch
symptom  the loss stays at 0.042 against 0.0068 in Keras, and all predictions are the same constant
kind     labels
defect   the loss compares only the last output with the next value of the series
fix      the target is the whole sequence shifted by one step, so the loss compares all outputs
data     stand-in, 1,152 generated sequences of a wave with values from 0 to 1
scale    sequences of 50 steps instead of 90
"""
from realbugs.kit import *


class RegressorLSTM(nn.Module):
    def __init__(self, fixed):
        super().__init__()
        self.fixed = fixed
        self.lstm1 = nn.LSTM(input_size=1, hidden_size=100)
        self.lstm2 = nn.LSTM(100, 50)
        self.lstm3 = nn.LSTM(50, 50)
        self.lstm4 = nn.LSTM(50, 50)
        self.dropout = nn.Dropout(p=0.3)
        self.linear = nn.Linear(in_features=50, out_features=1)

    def forward(self, x):
        x = x.view(50, -1, 1)  # as in the post
        for lstm in (self.lstm1, self.lstm2, self.lstm3, self.lstm4):
            x = self.dropout(lstm(x)[0])
        x = self.linear(x)
        return x.view(-1, 50) if self.fixed else x[-1]


def program(fixed, run):
    values = series(1152 + 320 + 50)
    values = (values - values.min()) / (values.max() - values.min())
    x = np.stack([values[i:i + 50] for i in range(1152 + 320)])
    y = np.stack([values[i + 1:i + 51] for i in range(1152 + 320)])
    (x, xv), (y, yv) = np.split(x, [1152]), np.split(y, [1152])
    model = RegressorLSTM(fixed)
    optimizer = torch.optim.RMSprop(model.parameters())
    run.watch(model, xv, lambda: minus_error(output(model, xv, size=32)[:, -1], yv[:, -1]))
    for epoch in run.epochs(15):
        for inputs, labels in minibatches(x, y if fixed else y[:, -1:], 32):
            optimizer.zero_grad()
            loss = F.mse_loss(model(inputs), labels)
            loss.backward()
            run.batch()
            optimizer.step()
