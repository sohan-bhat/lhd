"""How to teach a parabolic function to a neural net

library  Keras, rebuilt in PyTorch
symptom  after 999 epochs the learned curve is far away from the parabola and bends the other way
kind     optimizer
defect   Adam with a learning rate of 0.1
fix      SGD with a learning rate of 0.01
data     same, the 999 points of the post, for 15 epochs
"""
from realbugs.kit import *


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.dense_1 = nn.Linear(1, 1)
        self.dense_2 = nn.Linear(1, 1)
        for layer in (self.dense_1, self.dense_2):
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, x):
        return self.dense_2(self.dense_1(x) ** 2)


def f(x):
    return x ** 2 + 2 * x + 2


def program(fixed, run):
    questions = np.random.RandomState(42).rand(999, 1)
    test_questions = np.random.RandomState(43).rand(100, 1)
    model = Net()
    if fixed:
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=0.1, eps=1e-7)
    run.watch(model, test_questions, lambda: minus_error(output(model, test_questions), f(test_questions)))
    for epoch in run.epochs(15):
        for x, y in minibatches(questions, f(questions), 1):
            optimizer.zero_grad()
            loss = F.mse_loss(model(x), y)
            loss.backward()
            run.batch()
            optimizer.step()
