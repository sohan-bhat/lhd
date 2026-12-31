"""TensorFlow not updating weights

library  TensorFlow before 1.0, rebuilt in PyTorch
symptom  the weights keep the random start values in an endless loop of training steps
kind     loss
defect   the error is clipped to the range from minus 1 to 1, so an error of 10 gives no gradient
fix      the error is not clipped
data     same, the four rows of the post, also for the score
"""
from realbugs.kit import *


def program(fixed, run):
    s_t = torch.tensor([[1, 0, 0], [1, 0, 1], [1, 1, 0], [1, 0, 0]]).float()
    action = torch.tensor([0, 1, 0, 1])
    target_q = torch.tensor([10, -11, -12, 13]).float()
    rows = (np.arange(4), action.numpy())
    q = nn.Linear(3, 2)
    nn.init.normal_(q.weight, std=0.02)
    nn.init.zeros_(q.bias)
    optimizer = torch.optim.SGD(q.parameters(), lr=0.5)
    run.watch(q, s_t, lambda: minus_error(output(q, s_t)[rows], target_q))
    for epoch in run.epochs(10):
        for step in range(100):
            optimizer.zero_grad()
            q_acted = (q(s_t) * F.one_hot(action, 2)).sum(dim=1)
            delta = target_q - q_acted
            if not fixed:
                delta = delta.clamp(-1, 1)
            loss = delta.square().mean()
            loss.backward()
            run.batch()
            optimizer.step()
