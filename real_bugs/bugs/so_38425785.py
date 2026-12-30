"""Getting the opposite outputs from Tensorflow learn with OR gate

library  TensorFlow 1 learn, rebuilt in PyTorch
symptom  the predictions for the four inputs of an OR gate are 0, 0, 1 and 0, the reverse of the truth
kind     batch or epochs
defect   steps is 0.05, so the training ends after one step
fix      1,000 steps
data     same, the three rows of the post
"""
from realbugs.kit import *


class DNNClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.hidden_1 = nn.Linear(2, 5)
        self.hidden_2 = nn.Linear(5, 3)
        self.logits = nn.Linear(3, 1)
        for layer in (self.hidden_1, self.hidden_2, self.logits):
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, x):
        return self.logits(torch.relu(self.hidden_2(torch.relu(self.hidden_1(x)))))


def program(fixed, run):
    x, y = torch.tensor([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0]]), torch.tensor([[0.0], [1.0], [1.0]])
    xv, yv = np.float32([[1, 1], [1, 0], [0, 0], [0, 1]]), np.array([1, 1, 0, 1])
    model = DNNClassifier()
    optimizer = torch.optim.Adagrad(model.parameters(), lr=0.05, initial_accumulator_value=0.1)
    run.watch(model, xv, lambda: binary_accuracy(output(model, xv), yv, cut=0))
    last_step, max_steps = 0, 1000 if fixed else 0.05
    for epoch in run.epochs(10):
        for _ in range(100):
            # After the last step no gradient is computed and the network stays the same.
            train = last_step < max_steps
            optimizer.zero_grad()
            if train:
                F.binary_cross_entropy_with_logits(model(x), y).backward()
            run.batch()
            if train:
                optimizer.step()
                last_step += 1
