"""FastAI Multilayer LSTM not learning, accuracy decreases while training

library  PyTorch with fastai
symptom  the network does not learn, and the accuracy goes down while training
kind     network
defect   the LSTM cells are kept in a plain Python list, so the optimizer never gets the weights
fix      nn.ModuleList around the list of cells
data     same, the numbers from 1 to 9,999 in words, with 5 epochs recorded in halves
"""
from realbugs.kit import *

ONES = ("one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
        "seventeen eighteen nineteen").split()
TENS = "twenty thirty forty fifty sixty seventy eighty ninety".split()
sl, bs = 3, 64


def spell(n):
    if n >= 1000:
        return [ONES[n // 1000 - 1], "thousand"] + spell(n % 1000)
    if n >= 100:
        return [ONES[n // 100 - 1], "hundred"] + spell(n % 100)
    if n >= 20:
        return [TENS[n // 10 - 2]] + spell(n % 10)
    return [ONES[n - 1]] if n else []


def group_chunks(ds):
    m = len(ds) // bs
    return ds[[i + m * j for i in range(m) for j in range(bs)]]


class LSTMCell(nn.Module):
    def __init__(self, ni, nh):
        super().__init__()
        self.forget_gate = nn.Linear(ni + nh, nh)
        self.input_gate = nn.Linear(ni + nh, nh)
        self.cell_gate = nn.Linear(ni + nh, nh)
        self.output_gate = nn.Linear(ni + nh, nh)

    def forward(self, input, h, c):
        h = torch.cat([h, input], dim=1)
        c = c * torch.sigmoid(self.forget_gate(h))
        c = c + torch.sigmoid(self.input_gate(h)) * torch.tanh(self.cell_gate(h))
        return torch.sigmoid(self.output_gate(h)) * torch.tanh(c), c


class MyModel(nn.Module):
    def __init__(self, fixed, vocab_sz, n_hidden):
        super().__init__()
        self.i_h = nn.Embedding(vocab_sz, n_hidden)
        cells = [LSTMCell(bs, n_hidden) for _ in range(sl)]
        self.cells = nn.ModuleList(cells) if fixed else cells
        self.h_o = nn.Linear(n_hidden, vocab_sz)
        self.zero = torch.zeros(bs, n_hidden)
        self.reset()

    def reset(self):
        self.h = self.c = self.zero

    def step(self, x, h, c):
        x = self.i_h(x)
        for i, cell in enumerate(self.cells):
            h, c = cell(x[:, i, :], h, c)
        return self.h_o(h), h.detach(), c.detach()

    def forward(self, x):
        if self.training:
            out, self.h, self.c = self.step(x, self.h, self.c)
            return out
        found, h, c = [], self.zero, self.zero  # validation starts with an empty state and goes through batches of 64
        for batch in x.split(bs):
            out, h, c = self.step(batch, h, c)
            found.append(out)
        return torch.cat(found)


def program(fixed, run):
    tokens = [word for n in range(1, 10000) for word in [*spell(n), "."]][:-1]
    word2idx = {w: i for i, w in enumerate(dict.fromkeys(tokens))}
    nums = np.array([word2idx[w] for w in tokens])
    seqs = np.stack([nums[i:i + sl + 1] for i in range(0, len(nums) - sl - 1, sl)])
    cut = int(len(seqs) * 0.8)
    train, valid = torch.tensor(group_chunks(seqs[:cut])), group_chunks(seqs[cut:])
    xv, yv = valid[:, :sl], valid[:, sl]
    batches = train.split(bs)
    model = MyModel(fixed, len(word2idx), 64)
    matrices = [p for p in model.parameters() if p.dim() > 1]
    biases = [p for p in model.parameters() if p.dim() == 1]
    groups = [{"params": matrices, "weight_decay": 0.01}, {"params": biases, "weight_decay": 0}]
    optimizer = torch.optim.AdamW(groups, lr=1e-2, betas=(0.9, 0.99), eps=1e-5)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, 1e-2, total_steps=5 * len(batches), pct_start=0.25,
                                                   div_factor=25, final_div_factor=4000)
    hidden = {} if fixed else {f"cells.{i}.{name}": layer for i, cell in enumerate(model.cells)
                               for name, layer in cell.named_children()}
    run.watch(model, xv, lambda: accuracy(output(model, xv, size=len(xv)), yv), layers=hidden)
    half = len(batches) // 2
    for epoch in run.epochs(10):
        first = epoch % 2 == 1
        if first:
            model.reset()
        for batch in batches[:half] if first else batches[half:]:
            optimizer.zero_grad()
            loss = F.cross_entropy(model(batch[:, :sl]), batch[:, sl])
            loss.backward()
            run.batch()
            optimizer.step()
            schedule.step()
