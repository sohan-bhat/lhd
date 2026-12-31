"""Why Skorch show NAN in the every epoch?

library  PyTorch with skorch
symptom  the training loss and the validation loss are NaN in all 5 epochs
kind     input scale
defect   raw sale prices as the target and raw columns as the input give huge losses and gradients
fix      StandardScaler for the four number columns and for the prices
data     stand-in, 1,201 generated houses with the nine columns of the post in the same units
"""
from sklearn.preprocessing import StandardScaler

from realbugs.kit import *


class FeedForwardNN(nn.Module):
    def __init__(self, emb_dims, no_of_cont, lin_layer_sizes, output_size, emb_dropout, lin_layer_dropouts):
        super().__init__()
        self.emb_layers = nn.ModuleList([nn.Embedding(x, y) for x, y in emb_dims])
        sizes = [sum(y for x, y in emb_dims) + no_of_cont, *lin_layer_sizes]
        self.lin_layers = nn.ModuleList([nn.Linear(a, b) for a, b in zip(sizes, sizes[1:])])
        self.output_layer = nn.Linear(sizes[-1], output_size)
        for layer in (*self.lin_layers, self.output_layer):
            nn.init.kaiming_normal_(layer.weight)
        self.first_bn_layer = nn.BatchNorm1d(no_of_cont)
        self.bn_layers = nn.ModuleList([nn.BatchNorm1d(size) for size in lin_layer_sizes])
        for layer in (self.first_bn_layer, *self.bn_layers):
            nn.init.uniform_(layer.weight)  # the start scales before PyTorch 1.2
        self.emb_dropout_layer = nn.Dropout(emb_dropout)
        self.dropout_layers = nn.ModuleList([nn.Dropout(rate) for rate in lin_layer_dropouts])

    def forward(self, cont, cat):
        x = torch.cat([layer(cat[:, i]) for i, layer in enumerate(self.emb_layers)], 1)
        x = torch.cat([self.emb_dropout_layer(x), self.first_bn_layer(cont)], 1)
        for lin_layer, dropout_layer, bn_layer in zip(self.lin_layers, self.dropout_layers, self.bn_layers):
            x = dropout_layer(bn_layer(F.relu(lin_layer(x))))
        return self.output_layer(x)


def houses(count=1201):
    """LotFrontage, LotArea, 1stFlrSF and 2ndFlrSF, then the five columns with classes, and the price in dollars."""
    rng = np.random.default_rng(0)
    size = rng.normal(size=count)
    frontage = np.rint(70 + 10 * size + rng.normal(0, 22, count)).clip(21, 313)
    area = np.rint(9500 * np.exp(0.2 * size + rng.normal(0, 0.4, count))).clip(1300, 215245)
    first = np.rint(1160 + 250 * size + rng.normal(0, 280, count)).clip(334, 4692)
    second = np.rint(rng.normal(800, 230, count)).clip(110, 2065) * (rng.random(count) < 0.43)
    kind = rng.choice(15, count, p=[.37, .21, .1, .06, .05, .04, .04, .04, .035, .02, .012, .01, .008, .003, .002])
    zone = rng.choice(5, count, p=[0.01, 0.045, 0.01, 0.78, 0.155])
    street = rng.random(count) < 0.995
    shape = rng.choice(4, count, p=[0.33, 0.03, 0.01, 0.63])
    year = np.rint(2010 - rng.gamma(1.5, 26, count)).clip(1872)
    price = 110 * first + 90 * second + 1100 * (year - 1971) + 2 * area + rng.normal(0, 25000, count)
    classes = [np.unique(column, return_inverse=True)[1] for column in (kind, zone, street, shape, year)]
    return np.stack([frontage, area, first, second], 1), np.stack(classes, 1), np.rint(price).clip(34900)[:, None]


def program(fixed, run):
    cont, cat, price = houses()
    mean, std, target = 0, 1, price
    if fixed:
        cont = StandardScaler().fit_transform(cont)
        mean, std = price.mean(), price.std()
        target = StandardScaler().fit_transform(price)
    cont, cat, target = torch.tensor(cont).float(), torch.tensor(cat), torch.tensor(target).float()
    emb_dims = [(x, min(50, (x + 1) // 2)) for x in (cat.max(0).values + 1).tolist()]
    net = FeedForwardNN(emb_dims, no_of_cont=4, lin_layer_sizes=[50, 100], output_size=1, emb_dropout=0.04,
                        lin_layer_dropouts=[0.001, 0.01])
    optimizer = torch.optim.SGD(net.parameters(), lr=0.1)
    held_out = cont[:240], cat[:240]
    run.watch(net, held_out, lambda: minus_error(output(net, held_out) * std + mean, price[:240]))
    for epoch in run.epochs(10):
        for _ in range(3):
            for i in range(240, 1201, 128):
                optimizer.zero_grad()
                loss = F.mse_loss(net(cont[i:i + 128], cat[i:i + 128]), target[i:i + 128])
                loss.backward()
                run.batch()
                optimizer.step()
