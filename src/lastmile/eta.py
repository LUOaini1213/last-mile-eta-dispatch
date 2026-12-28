"""Seven ways to guess how long a parcel will take, and how the guesses are scored.

Every method returns three numbers per parcel: a low guess (5%), a middle one, a high one (95%).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .features import CATEGORY, NUMERIC

LEVELS = (0.05, 0.5, 0.95)


# ---------------------------------------------------------------- scoring

def pinball(y: np.ndarray, q: np.ndarray, level: float) -> float:
    e = y - q
    return float(np.mean(np.maximum(level * e, (level - 1) * e)))


def stretch(y: np.ndarray, low: np.ndarray, high: np.ndarray, cover: float = 0.9) -> float:
    """Minutes to add on both sides so that the band holds the wanted share of these parcels (can be negative)."""
    miss = np.maximum(low - y, y - high)
    k = int(np.ceil((len(y) + 1) * cover)) - 1
    return float(np.sort(miss)[min(k, len(y) - 1)])


def score(y: np.ndarray, p: np.ndarray, add: float = 0.0) -> dict:
    low, mid, high = np.maximum(p[:, 0] - add, 0), p[:, 1], p[:, 2] + add
    err = np.abs(y - mid)
    return {"n": len(y), "mae": float(err.mean()), "within30": float((err <= 30).mean()),
            "cover": float(((y >= low) & (y <= high)).mean()), "width": float((high - low).mean())}


# ---------------------------------------------------------------- tables of medians

class MedianTable:
    """Median of past times in the same group; groups with few parcels fall back to the next coarser one."""

    def __init__(self, keys: list[list[str]], least: int = 30):
        self.keys, self.least = keys, least

    def fit(self, f: pd.DataFrame, y: np.ndarray) -> "MedianTable":
        self.tables = []
        t = f[list({c for k in self.keys for c in k})].assign(y=y)
        for k in self.keys:
            g = t.groupby(k).y
            q = g.quantile(list(LEVELS)).unstack()
            self.tables.append(q[g.size() >= self.least])
        self.overall = np.quantile(y, LEVELS)
        return self

    def predict(self, f: pd.DataFrame) -> np.ndarray:
        out = np.tile(self.overall, (len(f), 1))
        for k, q in reversed(list(zip(self.keys, self.tables))):
            got = f[k].merge(q.reset_index(), on=k, how="left")[list(LEVELS)].to_numpy()
            have = ~np.isnan(got[:, 0])
            out[have] = got[have]
        return out


class Habit:
    """The courier will reach this place at the hour he or she usually does, minus now. The usual hour is either the
    mean clock time in this small area (ca_clock_left) or the weighted median of the most similar past parcels
    (near_left), both from the last four weeks. No history: the table of medians."""

    LEAST_MINUTES = 15.0                         # the usual time has already passed: soon

    def __init__(self, table: MedianTable, column: str = "ca_clock_left"):
        self.table, self.column = table, column

    def _mid(self, f: pd.DataFrame) -> np.ndarray:
        left = f[self.column].to_numpy(float)
        return np.where(np.isnan(left), self.table.predict(f)[:, 1], np.maximum(left, self.LEAST_MINUTES))

    def fit(self, f: pd.DataFrame, y: np.ndarray) -> "Habit":
        self.table.fit(f, y)
        self.spread = np.quantile(y - self._mid(f), [LEVELS[0], LEVELS[2]])
        return self

    def predict(self, f: pd.DataFrame) -> np.ndarray:
        m = self._mid(f)
        return np.maximum(np.stack([m + self.spread[0], m, m + self.spread[1]], 1), 0)


# ---------------------------------------------------------------- numbers for the linear model and the network

class Encoder:
    """Pull in the most extreme 0.2% of each column, fill gaps with the training mean, add a mark where a gap was,
    scale; number the categories (0 = never seen)."""

    def fit(self, f: pd.DataFrame) -> "Encoder":
        x = f[NUMERIC].to_numpy(float)
        self.low, self.high = np.nanquantile(x, 0.001, 0), np.nanquantile(x, 0.999, 0)
        x = np.clip(x, self.low, self.high)
        self.mean, self.std = np.nanmean(x, 0), np.nanstd(x, 0) + 1e-9
        self.gaps = np.isnan(x).mean(0) > 0.001
        self.codes = {c: {v: i + 1 for i, v in enumerate(sorted(f[c].unique()))} for c in CATEGORY}
        return self

    def numbers(self, f: pd.DataFrame) -> np.ndarray:
        x = f[NUMERIC].to_numpy(float)
        miss = np.isnan(x)
        z = np.where(miss, 0.0, (np.clip(x, self.low, self.high) - self.mean) / self.std)
        return np.hstack([z, miss[:, self.gaps].astype(float)]).astype(np.float32)

    def codes_of(self, f: pd.DataFrame, cols: list[str]) -> np.ndarray:
        return np.stack([f[c].map(self.codes[c]).fillna(0).to_numpy(int) for c in cols], 1)


class Linear:
    """A straight-line model with a little shrinkage; 0/1 columns for region, hour, place type and place in the week.
    rounds = 0: least squares, aims at the mean. rounds > 0: least absolute error, aims at the median; solved as a
    series of least-squares fits in which parcels that are far off count less and less."""

    COLS = ["region", "hour", "aoi_type", "weekday"]

    def __init__(self, shrink: float = 10.0, rounds: int = 0):
        self.shrink, self.rounds = shrink, rounds

    def _x(self, f: pd.DataFrame) -> np.ndarray:
        code = self.enc.codes_of(f, self.COLS)
        parts = [self.enc.numbers(f)]
        for j, c in enumerate(self.COLS):
            parts.append((code[:, j:j + 1] == np.arange(1, len(self.enc.codes[c]) + 1)).astype(np.float32))
        return np.hstack(parts)

    def fit(self, f: pd.DataFrame, y: np.ndarray) -> "Linear":
        self.enc = Encoder().fit(f)
        x = self._x(f).astype(float)
        self.mu, self.base = x.mean(0), float(y.mean())
        z = x - self.mu
        weight = np.ones(len(y))
        for k in range(self.rounds + 1):
            if k:
                weight = 1 / np.maximum(np.abs(y - self.base - z @ self.w), 1.0)
                weight /= weight.mean()
                self.base += float((weight * (y - self.base - z @ self.w)).sum() / weight.sum())
            zw = z * weight[:, None]
            self.w = np.linalg.solve(zw.T @ z + self.shrink * np.eye(z.shape[1]), zw.T @ (y - self.base))
        self.spread = np.quantile(y - self.base - z @ self.w, [LEVELS[0], LEVELS[2]])
        return self

    def predict(self, f: pd.DataFrame) -> np.ndarray:
        m = self.base + (self._x(f) - self.mu) @ self.w
        return np.maximum(np.stack([m + self.spread[0], m, m + self.spread[1]], 1), 0)


class Trees:
    """Gradient boosted trees (LightGBM), one model for each of the three numbers."""

    def __init__(self, leaves: int = 63, least: int = 100, rate: float = 0.05, rounds: int = 1500, seed: int = 0):
        self.p = dict(num_leaves=leaves, min_data_in_leaf=least, learning_rate=rate, verbose=-1, num_threads=2, seed=seed,
                      feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, deterministic=True, force_row_wise=True)
        self.rounds = rounds

    def _x(self, f: pd.DataFrame) -> pd.DataFrame:
        g = f[NUMERIC].copy()
        for c in CATEGORY:
            g[c] = f[c].map(self.codes[c]).fillna(0).astype(int)
        return g

    def fit(self, f, y, f_tune, y_tune, levels=LEVELS) -> "Trees":
        import lightgbm as lgb
        self.codes = {c: {v: i + 1 for i, v in enumerate(sorted(f[c].unique()))} for c in CATEGORY}
        x, xt, self.models = self._x(f), self._x(f_tune), []
        for q in levels:
            aim = {"objective": "l1"} if q == 0.5 else {"objective": "quantile", "alpha": q, "metric": "quantile"}
            a = lgb.Dataset(x, y, categorical_feature=CATEGORY, free_raw_data=True)
            b = lgb.Dataset(xt, y_tune, reference=a, categorical_feature=CATEGORY)
            self.models.append(lgb.train({**self.p, **aim}, a, self.rounds, [b], callbacks=[lgb.early_stopping(60, verbose=False)]))
        return self

    def predict(self, f: pd.DataFrame) -> np.ndarray:
        x = self._x(f)
        return np.maximum(np.sort(np.stack([m.predict(x) for m in self.models], 1), 1), 0)


# ---------------------------------------------------------------- the small network

EMBED = ["courier", "region", "aoi_type", "hour"]


def make_net(sizes: list[int], n_numbers: int, dims: dict[str, int], hidden: tuple[int, int], drop: float):
    import torch
    from torch import nn

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.tables = nn.ModuleList(nn.Embedding(s + 1, dims[c]) for c, s in zip(EMBED, sizes))
            wide = n_numbers + sum(dims[c] for c in EMBED)
            self.body = nn.Sequential(nn.Linear(wide, hidden[0]), nn.ReLU(), nn.Dropout(drop),
                                      nn.Linear(hidden[0], hidden[1]), nn.ReLU(), nn.Linear(hidden[1], 3))

        def forward(self, numbers, codes):
            looked_up = [t(codes[:, j]) for j, t in enumerate(self.tables)]
            out = self.body(torch.cat([numbers, *looked_up], 1))
            mid = out[:, 1:2]
            # the outer two are distances from the middle, so low <= middle <= high always holds
            return torch.cat([mid - nn.functional.softplus(out[:, :1]), mid, mid + nn.functional.softplus(out[:, 2:])], 1)

    return Net()


class Network:
    def __init__(self, hidden=(64, 32), courier_dim: int = 8, rate: float = 2e-3, drop: float = 0.1,
                 epochs: int = 40, patience: int = 5, batch: int = 512, seed: int = 0):
        self.hidden, self.rate, self.drop, self.epochs = tuple(hidden), rate, drop, epochs
        self.patience, self.batch, self.seed = patience, batch, seed
        self.dims = {"courier": courier_dim, "region": 4, "aoi_type": 3, "hour": 3}

    def _tensors(self, f, y=None):
        import torch
        parts = [torch.from_numpy(self.enc.numbers(f)), torch.from_numpy(self.enc.codes_of(f, EMBED))]
        if y is not None:
            parts.append(torch.from_numpy((np.asarray(y) / 100).astype(np.float32)))      # hundreds of minutes
        return parts

    def fit(self, f, y, f_tune, y_tune) -> "Network":
        import torch
        torch.set_num_threads(2)
        torch.manual_seed(self.seed)
        order = np.random.default_rng(self.seed)
        self.enc = Encoder().fit(f)
        x, c, t = self._tensors(f, y)
        xt, ct, tt = self._tensors(f_tune, y_tune)
        self.net = make_net([len(self.enc.codes[k]) for k in EMBED], x.shape[1], self.dims, self.hidden, self.drop)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.rate, weight_decay=1e-5)
        levels = torch.tensor(LEVELS)

        def loss_of(out, want):
            e = want[:, None] - out
            return torch.maximum(levels * e, (levels - 1) * e).sum(1).mean()

        best, wait, self.log = (np.inf, None), 0, []
        for _ in range(self.epochs):
            self.net.train()
            idx = torch.from_numpy(order.permutation(len(x)))
            for k in range(0, len(idx), self.batch):
                i = idx[k:k + self.batch]
                code = c[i].clone()
                code[torch.from_numpy(order.random(len(i)) < 0.03), 0] = 0        # some couriers hidden: teaches "unknown"
                opt.zero_grad()
                loss = loss_of(self.net(x[i], code), t[i])
                loss.backward()
                opt.step()
            self.net.eval()
            with torch.no_grad():
                now = float(loss_of(self.net(xt, ct), tt))
            self.log.append(round(now, 5))
            if now < best[0] - 1e-5:
                best, wait = (now, {k: v.clone() for k, v in self.net.state_dict().items()}), 0
            else:
                wait += 1
                if wait >= self.patience:
                    break
        self.net.load_state_dict(best[1])
        return self

    def predict(self, f: pd.DataFrame) -> np.ndarray:
        import torch
        self.net.eval()
        x, c = self._tensors(f)
        with torch.no_grad():
            return np.maximum(self.net(x, c).numpy().astype(float) * 100, 0)
