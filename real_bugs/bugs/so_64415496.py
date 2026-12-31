"""Custom training loop made with tf.Module initialized with zeros doesn't learn

library  TensorFlow 2, rebuilt in PyTorch
symptom  the loss stays at 10.445 and the accuracy at 0.352 in every epoch
kind     start weights
defect   the start weights are uniform from 0 to 1, so every weight is positive
fix      the start weights of GlorotUniform
data     same, the iris data with 125 training rows and 25 test rows
"""
from realbugs.kit import *


class SequentialModule(nn.Module):
    def __init__(self, fixed):
        super().__init__()
        self.dense1 = nn.Linear(4, 16)
        self.dense2 = nn.Linear(16, 32)
        self.dense3 = nn.Linear(32, 3)
        for layer in (self.dense1, self.dense2, self.dense3):
            nn.init.xavier_uniform_(layer.weight) if fixed else nn.init.uniform_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, x):
        x = torch.relu(self.dense1(x))
        x = torch.relu(self.dense2(x))
        return torch.softmax(self.dense3(x), dim=1)


def program(fixed, run):
    (x, y), (xv, yv) = table("iris", 1 / 6)
    my_model = SequentialModule(fixed)
    optimizer = torch.optim.Adam(my_model.parameters(), lr=0.001, eps=1e-7)
    run.watch(my_model, xv, lambda: accuracy(output(my_model, xv), yv))
    for epoch in run.epochs(10):
        for input_batch, label_batch in minibatches(x, y, 1):
            loss_value = keras.losses.sparse_categorical_crossentropy(label_batch, my_model(input_batch)).mean()
            optimizer.zero_grad()
            loss_value.backward()
            run.batch()
            optimizer.step()
