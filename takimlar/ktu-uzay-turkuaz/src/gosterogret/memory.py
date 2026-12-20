"""Memory bank of good-sample patch features. Teaching fills it; no gradient training."""

from __future__ import annotations

from pathlib import Path

import numpy as np

POLICIES = ("all", "random", "novelty")


def augment_bank(bank, bank_sq) -> np.ndarray:
    """(D+1, Nb) matrix [-2*bank, |bank|^2]^T so that [q, 1] @ aug = |b|^2 - 2 q.b in one GEMM."""
    return np.ascontiguousarray(np.concatenate([-2.0 * bank, bank_sq[:, None]], axis=1).T, np.float32)


def min_sq_dists(q, bank, bank_sq, chunk=512, aug=None) -> np.ndarray:
    """q: (Nq, D), bank: (Nb, D), bank_sq: (Nb,) = (bank**2).sum(1). Returns (Nq,) min squared L2.

    Uses ||q-b||^2 = |q|^2 + min_b(|b|^2 - 2 q.b): the bank term comes out of the matrix product
    and |q|^2 is added after the min, so only one pass over the (chunk, Nb) block follows the GEMM.
    Measured on the O1 (1024x128 query, 4096 bank): 228 ms naive -> ~110 ms.
    """
    if aug is None:
        aug = augment_bank(bank, bank_sq)
    q = np.ascontiguousarray(q, np.float32)
    q1 = np.empty((len(q), q.shape[1] + 1), np.float32)
    q1[:, :-1] = q
    q1[:, -1] = 1.0
    out = np.empty(len(q), np.float32)
    for s in range(0, len(q), chunk):
        out[s:s + chunk] = (q1[s:s + chunk] @ aug).min(axis=1)
    out += (q * q).sum(1)
    np.maximum(out, 0.0, out=out)
    return out


class MemoryBank:
    """Stores patch features of good samples.

    Policies:
      all      store everything; random-downsample when over max_size
      random   store a fixed-size random subset of each image (max_size // 16 patches)
      novelty  first image stored whole; the median nearest distance of the second image
               becomes add_threshold; later images store only patches above it
    """

    def __init__(self, dim, max_size=4096, policy="novelty", seed=0):
        if policy not in POLICIES:
            raise ValueError(f"unknown policy {policy!r}, expected one of {POLICIES}")
        self.dim = int(dim)
        self.max_size = int(max_size)
        self.policy = policy
        self.seed = int(seed)
        self.clear()

    def clear(self) -> None:
        self._bank = np.empty((0, self.dim), np.float32)
        self._sq = np.empty((0,), np.float32)
        self._aug = None
        self.add_threshold = None
        self.n_images = 0
        self._rng = np.random.default_rng(self.seed)

    def __len__(self) -> int:
        return len(self._bank)

    @property
    def vectors(self) -> np.ndarray:
        return self._bank

    def _append(self, feats) -> None:
        feats = np.ascontiguousarray(feats, np.float32)
        self._bank = np.concatenate([self._bank, feats])
        self._sq = np.concatenate([self._sq, (feats * feats).sum(1)])
        self._aug = None

    def _cap(self) -> None:
        if len(self._bank) > self.max_size:
            keep = np.sort(self._rng.choice(len(self._bank), self.max_size, replace=False))
            self._bank, self._sq = self._bank[keep], self._sq[keep]
            self._aug = None

    def add_image(self, feats) -> int:
        """Adds one image's features; returns how many vectors were actually stored."""
        feats = np.ascontiguousarray(feats, np.float32)
        if feats.ndim != 2 or feats.shape[1] != self.dim:
            raise ValueError(f"expected (N, {self.dim}) features, got {feats.shape}")
        before = len(self)
        if self.policy == "all":
            self._append(feats)
        elif self.policy == "random":
            n = min(len(feats), max(1, self.max_size // 16))
            idx = np.sort(self._rng.choice(len(feats), n, replace=False))
            self._append(feats[idx])
        else:  # novelty
            if len(self) == 0:
                self._append(feats)
            else:
                d = self.min_dists(feats)
                if self.add_threshold is None:
                    # floor at float32 cancellation noise of the |q|^2 - 2qb + |b|^2 expansion
                    noise = 1e-5 * float(self._sq.mean())
                    self.add_threshold = max(float(np.median(d)), noise)
                new = feats[d > self.add_threshold]
                if len(new):
                    self._append(new)
        self.n_images += 1
        added = len(self) - before
        self._cap()
        return added

    def min_dists(self, feats) -> np.ndarray:
        """(N,) squared L2 to the nearest stored vector."""
        if len(self) == 0:
            raise RuntimeError("memory bank is empty")
        if self._aug is None:
            self._aug = augment_bank(self._bank, self._sq)
        return min_sq_dists(feats, self._bank, self._sq, aug=self._aug)

    def save(self, path) -> None:
        np.savez_compressed(
            path, bank=self._bank, dim=self.dim, max_size=self.max_size, policy=self.policy,
            seed=self.seed, n_images=self.n_images,
            add_threshold=np.nan if self.add_threshold is None else self.add_threshold,
        )

    def load(self, path) -> None:
        with np.load(Path(path), allow_pickle=False) as z:
            bank = z["bank"].astype(np.float32)
            if bank.shape[1] != self.dim:
                raise ValueError(f"bank dim {bank.shape[1]} != {self.dim}")
            self.clear()
            self._append(bank)
            self.n_images = int(z["n_images"])
            t = float(z["add_threshold"])
            self.add_threshold = None if np.isnan(t) else t
