"""Loss function returns nan on time series dataset using tensorflow

library  TensorFlow 1, rebuilt in PyTorch
symptom  the mean squared error is nan from epoch 0
kind     input scale
defect   raw inputs from 0 to 9,999 make the gradient descent diverge
fix      a training sequence of the numbers from 0 to 9 with a batch size of 5
data     same, the counting numbers of the post, and the numbers from 10 to 99 for the score
"""
from realbugs.kit import *


def split_sequence(arr, timesteps):
    x = np.stack([arr[i:i + timesteps] for i in range(len(arr) - timesteps)])
    return torch.tensor(x).float(), torch.tensor(arr[timesteps:]).float()


def program(fixed, run):
    x, y = split_sequence(np.arange(10 if fixed else 10000), 3)
    xv, yv = split_sequence(np.arange(10, 100), 3)
    batch_size = 5 if fixed else 500
    model = nn.Linear(3, 1, bias=False)
    nn.init.uniform_(model.weight, -1, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.0005)
    run.watch(model, xv, lambda: minus_error(output(model, xv), yv))
    for epoch in run.epochs(16):
        for _ in range(25):  # 400 epochs, as in the post
            for rows in np.array_split(np.arange(len(x)), len(x) // batch_size):
                optimizer.zero_grad()
                error = model(x[rows]) - y[rows]  # shapes Bx1 and B in both versions, as in the post
                mse = error.square().mean()
                mse.backward()
                run.batch()
                optimizer.step()
