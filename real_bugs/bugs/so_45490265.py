"""Regression loss functions incorrect

library  PyTorch
symptom  the network fails to converge, and outputs such as -0.70, -0.16 and 0.28 meet labels of 6, 2.67 and 3.33
kind     network
defect   the forward function makes a new input layer and a new output layer in every call
fix      the forward function uses the layers of __init__, with the hidden layer once and the default dropout
data     same, the mean of three random whole numbers from 0 to 9
"""
from realbugs.kit import *


class Feedforward(nn.Module):
    def __init__(self, fixed):
        super().__init__()
        self.fixed = fixed
        self.num_hidden = 2
        self.input_layer = nn.Linear(3, 500)
        self.hidden_layer = nn.Linear(500, 500)
        self.output_layer = nn.Linear(500, 1)
        self.dropout_layer = nn.Dropout(p=0.2)

    def forward(self, x):
        if self.fixed:
            x = F.relu(self.input_layer(x))
            x = F.dropout(F.relu(self.hidden_layer(x)), training=self.training)
            return self.output_layer(x).view(-1)
        batch_size, feat_size = x.size()
        input_size = batch_size * feat_size
        self.input_layer = nn.Linear(input_size, 500)
        hidden = self.input_layer(x.reshape(1, input_size)).clamp(min=0)
        for _ in range(self.num_hidden):
            hidden = self.dropout_layer(F.relu(self.hidden_layer(hidden)))
        self.output_layer = nn.Linear(500, batch_size)
        return self.output_layer(hidden).view(batch_size)


def program(fixed, run):
    x = np.random.default_rng(0).integers(0, 10, (3200, 3)).astype(np.float32)
    y = x.mean(axis=1)
    x, y, xv, yv = torch.tensor(x[:3000]), torch.tensor(y[:3000]), x[3000:], y[3000:]
    network = Feedforward(fixed)
    optimizer = torch.optim.Adam(network.parameters(), lr=1e-1)
    # The score takes one row at a time, because the batch size of the post is 1
    run.watch(network, xv, lambda: minus_error(np.concatenate([output(network, row[None]) for row in xv]), yv))
    for epoch in run.epochs(15):
        for i in range((epoch - 1) * 200, epoch * 200):
            optimizer.zero_grad()
            loss = F.mse_loss(network(x[i:i + 1]), y[i:i + 1])
            loss.backward()
            run.batch()
            optimizer.step()
