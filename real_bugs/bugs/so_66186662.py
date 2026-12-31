"""model loss does not changing in pytorch

library  PyTorch
symptom  the training loss stays at 0.6900209 and the training accuracy at 0.53 for 100 epochs
kind     optimizer
defect   the optimizer holds the weights of another network with the name model1
fix      the optimizer holds the weights of the trained network
data     stand-in, 702 generated rows with 13 columns from about 0 to 1 and two classes of about the same size
"""
from realbugs.kit import *


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1_1 = nn.Linear(13, 512)
        self.fc1_2 = nn.Linear(512, 64)
        self.fc1_3 = nn.Linear(64, 10)

        self.fc2_1 = nn.Linear(13, 64)
        self.fc2_2 = nn.Linear(64, 512)
        self.fc2_3 = nn.Linear(512, 10)

        self.fc3_1 = nn.Linear(13, 128)
        self.fc3_2 = nn.Linear(128, 128)
        self.fc3_3 = nn.Linear(128, 10)

        self.fc_full_1 = nn.Linear(30, 64)
        self.fc_full_2 = nn.Linear(64, 128)
        self.fc_full_3 = nn.Linear(128, 2)

    def forward(self, x):
        x1 = F.relu(self.fc1_3(F.relu(self.fc1_2(F.relu(self.fc1_1(x))))))
        x2 = F.relu(self.fc2_3(F.relu(self.fc2_2(F.relu(self.fc2_1(x))))))
        x3 = F.relu(self.fc3_3(F.relu(self.fc3_2(F.relu(self.fc3_1(x))))))
        x = torch.cat((x1, x2, x3), dim=1)
        return self.fc_full_3(F.relu(self.fc_full_2(F.relu(self.fc_full_1(x)))))


def program(fixed, run):
    (x, y), (xv, yv) = classes(702, 13, scale=0.15, shift=0.5, test=0.188)
    x, y = torch.tensor(x), torch.tensor(y)
    model1, model = Net(), Net()
    optimizer = torch.optim.Adam((model if fixed else model1).parameters(), lr=0.05)
    run.watch(model, xv, lambda: accuracy(output(model, xv), yv))
    for epoch in run.epochs(20):
        for _ in range(5):  # 100 epochs, as in the post
            optimizer.zero_grad()
            loss = F.cross_entropy(model(x), y)
            loss.backward()
            run.batch()
            optimizer.step()
