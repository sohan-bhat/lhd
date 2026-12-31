"""Using tensorflow layers, model not trained

library  TensorFlow 1, rebuilt in PyTorch
symptom  the model always makes the same predictions, no matter how many epochs pass
kind     last activation
defect   a softmax on the last layer before softmax_cross_entropy, which applies a softmax too
fix      no activation on the last layer
data     stand-in, 2,000 generated rows with two inputs of 50 numbers and 4 classes, in batches of 32
"""
from realbugs.kit import *


class Net(nn.Module):
    def __init__(self, fixed):
        super().__init__()
        self.encoder = nn.Linear(100, 128)
        self.decoder = nn.Linear(128, 64)
        self.logits = nn.Linear(64, 4)
        self.activation = nn.Identity() if fixed else nn.Softmax(dim=1)
        for layer in (self.encoder, self.decoder, self.logits):
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, hl_input, bd_input):
        encoder = torch.relu(self.encoder(torch.cat([hl_input, bd_input], dim=1)))
        return self.activation(self.logits(self.decoder(encoder)))


def program(fixed, run):
    (x, y), (xv, yv) = classes(2000, 100, 4, spread=2)
    probe = xv[:, :50], xv[:, 50:]
    model = Net(fixed)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.1)
    run.watch(model, probe, lambda: accuracy(output(model, probe), yv))
    for epoch in run.epochs(15):
        for xb, yb in minibatches(x, y, 32):
            optimizer.zero_grad()
            loss = F.cross_entropy(model(xb[:, :50], xb[:, 50:]), yb)
            loss.backward()
            run.batch()
            optimizer.step()
