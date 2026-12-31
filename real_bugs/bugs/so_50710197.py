"""Tensorflow dynamic_rnn propagates nans for batch size greater than 1

library  TensorFlow 1, rebuilt in PyTorch
symptom  the loss and all states are nan from the second batch on
kind     other
defect   short sequences are filled up with nan, and the mask gives a gradient of 0 times nan
fix      short sequences are filled up with a number, here 0
data     same, the two batches of random sequences of the post, used many times
"""
from realbugs.kit import *


class DynamicRNN(nn.Module):
    """LSTMCell and dynamic_rnn of TensorFlow, where the state stays the same after the end of a sequence."""

    def __init__(self):
        super().__init__()
        self.kernel = nn.Linear(8 + 5, 4 * 5)
        nn.init.xavier_uniform_(self.kernel.weight)
        nn.init.zeros_(self.kernel.bias)

    def forward(self, inputs, lengths):
        c = h = torch.zeros(len(inputs), 5)
        for time, step in enumerate(inputs.unbind(dim=1)):
            i, j, f, o = self.kernel(torch.cat([step, h], dim=1)).chunk(4, dim=1)
            new_c = torch.sigmoid(f + 1) * c + torch.sigmoid(i) * torch.tanh(j)
            new_h = torch.sigmoid(o) * torch.tanh(new_c)
            inside = (time < lengths)[:, None]
            c, h = torch.where(inside, new_c, c), torch.where(inside, new_h, h)
        return h


def program(fixed, run):
    rng = np.random.default_rng(0)
    padding = 0 if fixed else np.nan
    batch_1, batch_2 = rng.normal(size=(3, 10, 8)), rng.normal(size=(3, 10, 8))
    batch_1[1, 6:] = padding
    batch_2[0, 8:] = padding
    batches = [(torch.Tensor(batch_1), torch.tensor([10, 6, 10])), (torch.Tensor(batch_2), torch.tensor([8, 10, 10]))]
    held_out = rng.normal(size=(200, 10, 8)), np.full(200, 10)
    model = DynamicRNN()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    # The loss of the post is the mean of the last states, which is lowest when every state is -1
    run.watch(model, held_out, lambda: minus_error(output(model, held_out), np.full((200, 5), -1)))
    for epoch in run.epochs(10):
        for _ in range(50):
            for input_vals, lengths in batches:
                optimizer.zero_grad()
                loss = model(input_vals, lengths).mean()
                loss.backward()
                run.batch()
                optimizer.step()
