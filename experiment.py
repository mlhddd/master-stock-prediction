"""Compare cross-sectional losses on identical walk-forward splits."""

import argparse
from dataclasses import dataclass
from statistics import fmean

import torch
from torch import Tensor
from torch.nn import functional as F

from master import MASTER


@dataclass
class Panel:
    features: Tensor  # [session, firm, feature]
    market: Tensor  # [session, market feature]
    members: Tensor  # [session, firm] as of the signal date
    returns: Tensor  # [session, firm] ending on that date

    def sample(self, t, history=8):
        if t < history - 1 or t + 1 >= len(self.returns):
            raise IndexError("Need complete history and a next-session label")
        window = slice(t - history + 1, t + 1)
        mask = self.members[t]
        stock = self.features[window, mask].transpose(0, 1)
        market = self.market[window].expand(len(stock), -1, -1)
        x = torch.cat((stock, market), dim=2)
        y = self.returns[t + 1, mask]
        if len(y) < 3 or not torch.isfinite(x).all() or not torch.isfinite(y).all():
            raise ValueError(
                "Need at least three members and complete inputs and returns"
            )
        return x, y


def simulate(seed=17):
    g = torch.Generator().manual_seed(seed)
    days, firms = 111, 32
    x = torch.randn(days, firms, 6, generator=g)
    market = torch.randn(days, 2, generator=g)
    returns = torch.randn(days, firms, generator=g)
    # Which feature is informative depends on the observed market state.
    signal = torch.where(market[:, :1] > 0, x[:, :, 0], x[:, :, 1])
    returns[1:] += 0.65 * signal[:-1]
    members = torch.ones(days, firms, dtype=torch.bool)
    members[:55, -4:] = False
    members[55:, :4] = False
    return Panel(x, market, members, returns * 0.01)


def folds(days, history=8, train=48, test=18):
    """Leave the signal immediately preceding each test block unused."""
    if min(train, test, history) < 1:
        raise ValueError("Lengths must be positive")
    for start in range(history + train, days - test, test):
        yield range(start - train - 1, start - 1), range(start, start + test)


def ic(x, y):
    # The same normalization on both vectors avoids sample-size scaling.
    return F.cosine_similarity(x - x.mean(), y - y.mean(), dim=0)


def ranks(x):
    """One-based midranks for ties."""
    _, inverse, counts = torch.unique(
        x, sorted=True, return_inverse=True, return_counts=True
    )
    return (counts.cumsum(0) - (counts - 1) / 2)[inverse]


def fit(panel, train, loss, beta, epochs, seed):
    torch.manual_seed(seed)
    d = panel.features.size(-1)
    model = MASTER(d, 24, 4, 2, 0.1, 0.1, d, d + panel.market.size(-1), beta)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    batches = [panel.sample(t) for t in train]
    model.train()
    for _ in range(epochs):
        for x, y in batches:
            pred = model(x)
            if loss == "IC":
                cost = -ic(pred, y)
            else:
                target = (y - y.mean()) / y.std(correction=0).clamp_min(1e-8)
                cost = F.mse_loss(pred, target)
            optimizer.zero_grad()
            cost.backward()
            optimizer.step()
    return model.eval()


@torch.no_grad()
def evaluate(panel, test, model=None):
    for t in test:
        x, y = panel.sample(t)
        pred = x[:, -1, 0] if model is None else model(x)
        yield float(ic(pred, y)), float(ic(ranks(pred), ranks(y)))


def run(panel, epochs, seed):
    splits = list(folds(len(panel.returns)))
    if not splits:
        raise ValueError("Insufficient sessions for one complete fold")
    print("method     beta  sessions   mean IC   rank IC")
    for loss, beta in [("feature 0", None), ("MSE", 5), ("IC", 5), ("IC", 1)]:
        scores = []
        for i, (train, test) in enumerate(splits):
            model = (
                None
                if beta is None
                else fit(panel, train, loss, beta, epochs, seed + i)
            )
            scores.extend(evaluate(panel, test, model))
        raw, rank = zip(*scores)
        print(
            f"{loss:10} {str(beta or '-'):>4} {len(scores):9} {fmean(raw):9.4f} {fmean(rank):9.4f}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("epochs must be positive")
    torch.set_num_threads(1)
    run(simulate(args.seed), args.epochs, args.seed)
